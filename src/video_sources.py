"""
Frame sources
=============
* SyntheticSkySource   - procedural sky + treeline simulator with ground-truth boxes and
                         scripted scenarios (one per SIG-* signal) - zero downloads needed.
* CvVideoSource        - local video file (loops) through OpenCV.
* ThreadedStreamSource - LIVE sources: drone feed (RTSP / HTTP-MJPEG / UDP / RTMP), phone camera
                         (IP Webcam, DroidCam, MJPEG, RTSP) or USB/webcam index.  A reader thread
                         drains the network socket continuously (so latency never accumulates),
                         keeps a small newest-wins frame buffer, reconnects automatically with
                         exponential back-off and exposes connection status + measured FPS.

Every source returns (frame_bgr, meta).  meta["t"] is the capture time in seconds (video time for
files / simulator, wall-clock time for live feeds) - the pipeline derives dt from it, so the
3-second intrusion rule and Time-to-Impact stay correct at any playback rate.
"""
from __future__ import annotations

import math
import os
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from config import settings as cfg

Packet = Tuple[np.ndarray, Dict[str, Any]]

# Low-latency FFmpeg defaults for RTSP (TCP is the most reliable over Wi-Fi). Harmless for other schemes.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")


class FrameSource(ABC):
    name: str = "source"
    fps: float = cfg.NOMINAL_FPS
    is_synthetic: bool = False
    is_live: bool = False

    @abstractmethod
    def read(self) -> Optional[Packet]:
        """Return (BGR frame, meta) or None when exhausted."""

    def release(self) -> None:  # pragma: no cover
        pass

    def link_info(self) -> Dict[str, Any]:
        """Connection telemetry for the UI (files / simulator are always 'LOCAL')."""
        return {"state": "LOCAL", "fps": self.fps, "latency_ms": 0.0, "reconnects": 0, "dropped": 0, "error": ""}


def redact_url(url: Union[str, int]) -> str:
    """Hide user:password@ in stream URLs before they reach logs / UI."""
    s = str(url)
    if "://" in s and "@" in s.split("://", 1)[1].split("/", 1)[0]:
        scheme, rest = s.split("://", 1)
        host = rest.split("@", 1)[1]
        return f"{scheme}://***@{host}"
    return s


# ==========================================================================
# Local video file
# ==========================================================================
class CvVideoSource(FrameSource):
    def __init__(self, source, max_width: int = 1280, loop: bool = True):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")
        self.is_file = isinstance(source, str)
        self.loop = loop and self.is_file
        self.max_width = max_width
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(min(60, max(5, fps))) if fps and fps > 1 else float(cfg.NOMINAL_FPS)
        self.name = f"VIDEO:{os.path.basename(str(source))}" if self.is_file else f"CAM:{source}"
        self.idx = 0

    def read(self) -> Optional[Packet]:
        ok, frame = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            if not ok:
                return None
        h, w = frame.shape[:2]
        if w > self.max_width:
            s = self.max_width / w
            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.idx += 1
        return frame, {"frame_idx": self.idx, "truth": None, "synthetic": False, "t": self.idx / self.fps}

    def release(self) -> None:
        self.cap.release()


# ==========================================================================
# Live sources (drone feed / phone camera / webcam)
# ==========================================================================
class ThreadedStreamSource(FrameSource):
    """Background-thread reader with newest-frame buffering and automatic reconnect.

    states: CONNECTING -> LIVE -> (RECONNECTING | STALLED) -> LIVE ... ; STOPPED after release().
    fps_limit > 0 caps how often read() hands out frames (frame-rate control for slow laptops).
    """

    is_live = True

    def __init__(self, url: Union[str, int], kind: str = "LIVE", max_width: int = 1280,
                 buffer_frames: int = cfg.STREAM_BUFFER_FRAMES, fps_limit: float = 0.0):
        self.url = url
        self.kind = kind
        self.max_width = max_width
        self.fps_limit = float(fps_limit)
        self.name = f"{kind}:{redact_url(url)}"
        self.fps = 25.0
        self._buf: Deque[Tuple[np.ndarray, float]] = deque(maxlen=max(1, buffer_frames))
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._seq = 0
        self._last_seq = 0
        self._t0 = time.monotonic()
        self._last_emit = 0.0
        self.state = "CONNECTING"
        self.error = ""
        self.reconnects = 0
        self.dropped = 0
        self.latency_ms = 0.0
        self._fps_ema = 0.0
        self._last_frame_t = 0.0
        self.frame_idx = 0
        self._thread = threading.Thread(target=self._run, name=f"reader-{kind}", daemon=True)
        self._thread.start()

    # -- reader thread ------------------------------------------------------
    def _open(self) -> Optional[cv2.VideoCapture]:
        src = self.url
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
        else:
            try:
                cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
            except (TypeError, cv2.error):
                cap = cv2.VideoCapture(src)
        if cap is not None and cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:  # noqa: BLE001
                pass
            return cap
        if cap is not None:
            cap.release()
        return None

    def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            self.state = "CONNECTING" if self.reconnects == 0 and attempt == 0 else "RECONNECTING"
            cap = self._open()
            if cap is None:
                self.error = "cannot open stream"
                delay = cfg.STREAM_BACKOFF_S[min(attempt, len(cfg.STREAM_BACKOFF_S) - 1)]
                attempt += 1
                self.state = "RECONNECTING"
                if self._stop.wait(delay):
                    break
                continue
            attempt = 0
            self.error = ""
            last_ok = time.monotonic()
            while not self._stop.is_set():
                ok, frame = cap.read()
                now = time.monotonic()
                if not ok or frame is None:
                    if now - last_ok > 1.5 or not ok:
                        self.error = "read failed / stream ended"
                        break
                    continue
                if now - last_ok > 0 and self._last_frame_t:
                    inst = 1.0 / max(1e-3, now - self._last_frame_t)
                    self._fps_ema = inst if self._fps_ema == 0 else 0.9 * self._fps_ema + 0.1 * inst
                    self.fps = max(1.0, self._fps_ema)
                self._last_frame_t = now
                last_ok = now
                self.state = "LIVE"
                with self._cond:
                    if len(self._buf) == self._buf.maxlen:
                        self.dropped += 1
                    self._buf.append((frame, now))
                    self._seq += 1
                    self._cond.notify_all()
            cap.release()
            if self._stop.is_set():
                break
            self.reconnects += 1
            self.state = "RECONNECTING"
            if isinstance(self.url, int):         # local camera: retry quickly
                self._stop.wait(0.5)
        self.state = "STOPPED"

    # -- consumer API -------------------------------------------------------
    def set_fps_limit(self, fps: float) -> None:
        self.fps_limit = max(0.0, float(fps))

    def _no_signal(self, text: str) -> Packet:
        w = min(self.max_width, cfg.FRAME_WIDTH)
        h = int(w * 9 / 16)
        img = np.full((h, w, 3), 14, np.uint8)
        cv2.putText(img, "NO SIGNAL", (w // 2 - 110, h // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (90, 90, 255), 2, cv2.LINE_AA)
        cv2.putText(img, text, (w // 2 - 170, h // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 176, 255), 1, cv2.LINE_AA)
        return img, {"frame_idx": self.frame_idx, "truth": None, "synthetic": False,
                     "t": time.monotonic() - self._t0, "no_signal": True, "live": True}

    def read(self) -> Optional[Packet]:
        if self._stop.is_set():
            return None
        if self.fps_limit > 0:                                    # frame-rate control
            wait = 1.0 / self.fps_limit - (time.monotonic() - self._last_emit)
            if wait > 0:
                time.sleep(wait)
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._last_seq or self._stop.is_set(), timeout=0.6)
            if self._stop.is_set():
                return None
            if self._seq == self._last_seq or not self._buf:
                stale = time.monotonic() - self._last_frame_t > cfg.STREAM_STALE_S if self._last_frame_t else False
                if stale and self.state == "LIVE":
                    self.state = "STALLED"
                return self._no_signal(f"{self.state}  {self.error}".strip())
            frame, t_cap = self._buf[-1]
            self.dropped += len(self._buf) - 1                    # older buffered frames are discarded
            self._buf.clear()
            self._last_seq = self._seq
        self._last_emit = time.monotonic()
        self.latency_ms = (self._last_emit - t_cap) * 1000.0
        h, w = frame.shape[:2]
        if w > self.max_width:
            s = self.max_width / w
            frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.frame_idx += 1
        return frame, {"frame_idx": self.frame_idx, "truth": None, "synthetic": False,
                       "t": t_cap - self._t0, "live": True}

    def link_info(self) -> Dict[str, Any]:
        stalled = self._last_frame_t and time.monotonic() - self._last_frame_t > cfg.STREAM_STALE_S
        state = "STALLED" if (self.state == "LIVE" and stalled) else self.state
        return {"state": state, "fps": round(self._fps_ema, 1), "latency_ms": round(self.latency_ms, 0),
                "reconnects": self.reconnects, "dropped": self.dropped, "error": self.error}

    def __del__(self):
        try:
            self._stop.set()
        except Exception:  # noqa: BLE001
            pass

    def release(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=3.0)


# ==========================================================================
# Procedural simulator
# ==========================================================================
@dataclass
class _Actor:
    id: int
    cls: str                    # drone | bird | jet | friendly_ac | soldier | intruder
    pos: np.ndarray
    vel: np.ndarray
    size: float
    mode: str = "free"          # free | attack | pace | cross
    phase: float = 0.0
    flap_hz: float = 8.0
    age: float = 0.0
    target: Optional[np.ndarray] = None
    base_ang: float = 0.0
    bounds: Tuple[float, float] = (0.0, 0.0)
    entered: bool = False
    life: float = 1e9


def _rot(v: np.ndarray, ang: float) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class SyntheticSkySource(FrameSource):
    """Deterministic (seeded) scene with scripted scenarios for every GARUDA-EYE signal.

    Ground layout (default zones): FOREST PERIMETER = bottom-left, SENSITIVE SECTOR ALPHA = centre.
    Soldiers patrol the bottom-right (outside every zone); the intruder walks into the forest zone
    and loiters; the attack drone dives on the centre sector; jets cross high and fast.
    """

    is_synthetic = True

    def __init__(self, width: int = cfg.FRAME_WIDTH, height: int = cfg.FRAME_HEIGHT,
                 fps: float = cfg.NOMINAL_FPS, seed: int = 7, scenario: str = cfg.SIM_SCENARIOS[0]):
        self.W, self.H, self.fps = width, height, float(fps)
        self.scenario = scenario
        self.name = "SIM:" + scenario.split(" ")[0]
        self.rng = np.random.default_rng(seed)
        self.frame_idx = 0
        self.actors: List[_Actor] = []
        self._next_id = 1
        self.zone_center = np.array([width * 0.5, height * 0.55])
        self._build_background()
        self._populate()

    # -- background ---------------------------------------------------------
    def _fbm(self, h: int, w: int, octaves: int = 5) -> np.ndarray:
        out = np.zeros((h, w), np.float32)
        amp, tot = 1.0, 0.0
        for o in range(octaves):
            cell = max(4, int(160 / (2 ** o)))
            small = self.rng.random((h // cell + 2, w // cell + 2)).astype(np.float32)
            out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            tot += amp
            amp *= 0.5
        return out / tot

    def _build_background(self) -> None:
        H, W = self.H, self.W
        top = np.array([120, 74, 40], np.float32)      # BGR deep sky blue
        hor = np.array([226, 206, 176], np.float32)    # BGR pale horizon
        g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None] ** 0.8
        self.sky = np.repeat(top * (1 - g) + hor * g, W, axis=1)  # (H,W,3)

        cl = self._fbm(H, 2 * W)
        alpha = np.clip((cl - 0.52) * 3.4, 0, 1) * 0.88
        alpha *= (1.0 - np.linspace(0, 1, H, dtype=np.float32)[:, None] * 0.55)
        self.cloud = alpha.astype(np.float32)

        # treeline silhouette
        xs = np.arange(W)
        ridge = (H * 0.78 + 14 * np.sin(xs / 90.0) + 7 * np.sin(xs / 31.0 + 1.3)
                 + self.rng.normal(0, 3.0, W).cumsum() * 0.02)
        trees = (self.rng.random(W) > 0.55) * self.rng.integers(2, 11, W)
        ridge = ridge - trees
        mask = np.zeros((H, W), np.uint8)
        for x in range(W):
            mask[int(max(0, ridge[x])):, x] = 1
        self.terrain_mask = mask.astype(bool)[..., None]
        tone = (18 + 10 * (np.arange(H)[:, None] / H)).astype(np.float32)
        self.terrain_img = np.repeat(np.stack([tone * 0.9, tone * 1.25, tone * 0.8], -1), W, axis=1)

    def _render_background(self) -> np.ndarray:
        off = int(self.frame_idx * 0.35) % self.W
        a = self.cloud[:, off:off + self.W][..., None]
        frame = self.sky * (1 - a) + 252.0 * a
        frame = np.where(self.terrain_mask, self.terrain_img, frame)
        frame += self.rng.normal(0, 2.2, (self.H, self.W, 1)).astype(np.float32)
        return np.clip(frame, 0, 255).astype(np.uint8)

    # -- actor management ---------------------------------------------------
    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _edge_spawn(self) -> np.ndarray:
        side = self.rng.choice(["L", "R", "T"])
        if side == "L":
            return np.array([-20.0, self.rng.uniform(0.10, 0.34) * self.H])
        if side == "R":
            return np.array([self.W + 20.0, self.rng.uniform(0.10, 0.34) * self.H])
        return np.array([self.rng.uniform(0.1, 0.9) * self.W, -20.0])

    def _spawn(self, cls: str, mode: str = "free", interior: bool = False) -> None:
        rng, W, H = self.rng, self.W, self.H
        if cls == "drone":
            pos = (np.array([rng.uniform(0.15, 0.85) * W, rng.uniform(0.10, 0.30) * H]) if interior
                   else self._edge_spawn())
            goal = np.array([rng.uniform(0.2, 0.8) * W, rng.uniform(0.10, 0.30) * H])
            d = goal - pos
            d /= (np.linalg.norm(d) + 1e-6)
            a = _Actor(self._new_id(), "drone", pos, d * rng.uniform(40, 80), size=rng.uniform(11, 18),
                       mode=mode, flap_hz=rng.uniform(1.5, 3.0))
            if mode == "attack":
                a.target = self.zone_center + rng.normal(0, 10, 2)
        elif cls == "bird":
            pos = np.array([rng.uniform(0.1, 0.9) * W, rng.uniform(0.08, 0.34) * H]) if interior else self._edge_spawn()
            ang = rng.uniform(0, 2 * math.pi)
            a = _Actor(self._new_id(), "bird", pos, np.array([math.cos(ang), math.sin(ang)]) * rng.uniform(60, 140),
                       size=rng.uniform(12, 24), flap_hz=rng.uniform(5.5, 9.5), base_ang=ang)
        elif cls in ("jet", "friendly_ac"):
            left = rng.random() < 0.5
            y = rng.uniform(0.08, 0.26) * H
            speed = rng.uniform(380, 460) if cls == "jet" else rng.uniform(110, 160)
            a = _Actor(self._new_id(), cls, np.array([-70.0 if left else W + 70.0, y]),
                       np.array([1.0 if left else -1.0, rng.uniform(-0.02, 0.02)]) * speed,
                       size=rng.uniform(40, 54) if cls == "jet" else rng.uniform(34, 46), mode="cross")
        elif cls == "soldier":
            x = rng.uniform(0.56, 0.76) * W
            a = _Actor(self._new_id(), "soldier", np.array([x, rng.uniform(0.88, 0.94) * H]),
                       np.array([rng.choice([-1, 1]) * rng.uniform(18, 26), 0.0]), size=34, mode="pace",
                       bounds=(0.54 * W, 0.78 * W), entered=True, flap_hz=1.6)
        else:  # intruder: enters the forest zone from the right, then paces inside it
            a = _Actor(self._new_id(), "intruder", np.array([0.42 * W, 0.90 * H]), np.array([-30.0, 0.0]),
                       size=34, mode="pace", bounds=(0.08 * W, 0.28 * W), flap_hz=1.6, life=26.0)
        a.phase = rng.uniform(0, 6.28)
        self.actors.append(a)

    def _populate(self) -> None:
        sc = self.scenario
        for _ in range(3):
            self._spawn("bird", interior=True)
        if sc.startswith(("FULL", "SIG-SAFE", "BENCH")):
            self._spawn("soldier")
            self._spawn("soldier")
        if sc.startswith(("SIG-UAV",)):
            self._spawn("drone", interior=True)
        if sc.startswith("BENCH"):
            self._spawn("drone", interior=True)
            self._spawn("intruder")

    def _count(self, cls: str, mode: Optional[str] = None) -> int:
        return sum(1 for a in self.actors if a.cls == cls and (mode is None or a.mode == mode))

    def _schedule(self) -> None:
        sc, t, rng = self.scenario, self.frame_idx / self.fps, self.rng
        if self._count("bird") < 3 and rng.random() < 0.03:
            self._spawn("bird")
        every = lambda period, offset: t >= offset and abs((t - offset) % period) < 0.5 / self.fps

        if sc.startswith("FULL"):
            c = t % 60.0
            ph = lambda s: abs(c - s) < 0.5 / self.fps
            if ph(4) and not self._count("friendly_ac"):
                self._spawn("friendly_ac")
            if ph(8) and not self._count("intruder"):
                self._spawn("intruder")
            if ph(24) and not self._count("drone", "attack"):
                self._spawn("drone", mode="attack")
            if ph(46) and not self._count("jet"):
                self._spawn("jet")
        elif sc == "SIG-SAFE":
            if every(14, 3) and not self._count("friendly_ac"):
                self._spawn("friendly_ac")
        elif sc == "SIG-INTRUSION":
            if self._count("soldier") == 0 and t < 0.1:
                self._spawn("soldier")
            if every(30, 2) and not self._count("intruder"):
                self._spawn("intruder")
        elif sc == "SIG-UAV":
            if self._count("drone") < 1 and rng.random() < 0.02:
                self._spawn("drone")
        elif sc == "SIG-AIR-STRIKE":
            if every(10, 2) and not self._count("jet"):
                self._spawn("jet")
        elif sc == "SIG-DANGER-ZONE":
            if every(18, 2) and not self._count("drone", "attack"):
                self._spawn("drone", mode="attack")
            if every(18, 11) and not self._count("jet"):
                self._spawn("jet")
        elif sc.startswith("BENCH"):
            if every(6, 1) and not self._count("jet"):
                self._spawn("jet")
            if every(9, 3) and not self._count("friendly_ac"):
                self._spawn("friendly_ac")
            if every(12, 2) and not self._count("drone", "attack"):
                self._spawn("drone", mode="attack")
            if self._count("intruder") == 0 and every(8, 1):
                self._spawn("intruder")

    def _advance(self, a: _Actor, dt: float) -> None:
        a.age += dt
        a.phase += 2 * math.pi * a.flap_hz * dt
        if a.cls in ("soldier", "intruder"):
            lo, hi = a.bounds
            if a.cls == "intruder" and not a.entered and a.pos[0] <= hi:
                a.entered = True
            if a.entered:
                if a.pos[0] <= lo and a.vel[0] < 0:
                    a.vel[0] = abs(a.vel[0]) * 0.7
                elif a.pos[0] >= hi and a.vel[0] > 0:
                    a.vel[0] = -abs(a.vel[0])
        elif a.mode == "attack" and a.target is not None:
            d = a.target - a.pos
            n = np.linalg.norm(d)
            speed = min(190.0, 75.0 + 14.0 * a.age)
            a.vel = d / (n + 1e-6) * speed
            a.vel = a.vel + np.array([-a.vel[1], a.vel[0]]) / (speed + 1e-6) * math.sin(a.age * 2.1) * 6
        elif a.cls == "drone":
            a.vel = _rot(a.vel, self.rng.normal(0, 0.012))
            inside = 0.05 * self.W < a.pos[0] < 0.95 * self.W and 0.05 * self.H < a.pos[1] < 0.32 * self.H
            if not inside and a.age > 2:                       # patrol drones stay in the upper sky band
                to_c = np.array([self.W * 0.5, self.H * 0.2]) - a.pos
                a.vel = a.vel * 0.97 + to_c / (np.linalg.norm(to_c) + 1e-6) * 2.0
        elif a.cls == "bird":
            ang = math.atan2(a.vel[1], a.vel[0])
            err = (a.base_ang - ang + math.pi) % (2 * math.pi) - math.pi
            ang += 0.04 * err + self.rng.normal(0, 0.13)
            sp = float(np.clip(np.linalg.norm(a.vel) + self.rng.normal(0, 3), 50, 150))
            a.vel = np.array([math.cos(ang), math.sin(ang)]) * sp
            if a.pos[1] > 0.45 * self.H:
                a.base_ang = -abs(a.base_ang)
        a.pos = a.pos + a.vel * dt

    def _expired(self, a: _Actor) -> bool:
        m = 90
        out = a.pos[0] < -m or a.pos[0] > self.W + m or a.pos[1] < -m or a.pos[1] > self.H + m
        if a.mode == "attack" and a.target is not None and np.linalg.norm(a.target - a.pos) < 14:
            return True
        if a.age > a.life:
            return True
        return bool(out and a.age > 2.0)

    # -- drawing ------------------------------------------------------------
    @staticmethod
    def _bbox(pts: np.ndarray, pad: float = 2.0) -> Tuple[float, float, float, float]:
        return (float(pts[:, 0].min() - pad), float(pts[:, 1].min() - pad),
                float(pts[:, 0].max() + pad), float(pts[:, 1].max() + pad))

    def _draw(self, img: np.ndarray, a: _Actor) -> Tuple[float, float, float, float]:
        cx, cy = a.pos
        ai = lambda p: (int(round(p[0])), int(round(p[1])))
        if a.cls == "drone":
            r = a.size / 2
            ends = np.array([[cx + r * math.cos(a.phase + k * math.pi / 2 + math.pi / 4),
                              cy + r * math.sin(a.phase + k * math.pi / 2 + math.pi / 4)] for k in range(4)])
            for e in ends:
                cv2.line(img, ai((cx, cy)), ai(e), (36, 36, 44), 1, cv2.LINE_AA)
                cv2.circle(img, ai(e), max(1, int(r * 0.30)), (24, 24, 30), -1, cv2.LINE_AA)
            cv2.circle(img, ai((cx, cy)), max(1, int(r * 0.28)), (52, 52, 62), -1, cv2.LINE_AA)
            pts = ends
        elif a.cls == "bird":
            flap = math.sin(a.phase)
            s = a.size
            local = np.array([[-0.5 * s, -0.40 * s * flap], [-0.25 * s, -0.20 * s * flap - 1],
                              [0, 0], [0.25 * s, -0.20 * s * flap - 1], [0.5 * s, -0.40 * s * flap]])
            th = math.atan2(a.vel[1], a.vel[0]) + math.pi / 2
            pts = np.array([_rot(p, th) for p in local]) + np.array([cx, cy])
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (28, 28, 34), 2, cv2.LINE_AA)
        elif a.cls == "jet":                                   # dark delta-wing, afterburner glow
            L = a.size
            th = math.atan2(a.vel[1], a.vel[0])
            f = np.array([math.cos(th), math.sin(th)])
            n = np.array([-f[1], f[0]])
            c = np.array([cx, cy])
            nose, tail = c + f * L * 0.55, c - f * L * 0.45
            wl, wr = c - f * L * 0.35 + n * L * 0.42, c - f * L * 0.35 - n * L * 0.42
            notch = c - f * L * 0.22
            poly = np.round(np.array([nose, wl, notch, wr])).astype(np.int32)
            cv2.fillPoly(img, [poly], (62, 62, 72), cv2.LINE_AA)
            cv2.polylines(img, [poly], True, (30, 30, 36), 1, cv2.LINE_AA)
            cv2.circle(img, ai(tail), 3, (60, 150, 255), -1, cv2.LINE_AA)
            pts = np.array([nose, wl, wr, tail])
        elif a.cls == "friendly_ac":
            L = a.size
            th = math.atan2(a.vel[1], a.vel[0])
            fwd = np.array([math.cos(th), math.sin(th)])
            nrm = np.array([-fwd[1], fwd[0]])
            nose, tail = np.array([cx, cy]) + fwd * L * 0.5, np.array([cx, cy]) - fwd * L * 0.5
            w1, w2 = np.array([cx, cy]) + nrm * L * 0.4 + fwd * L * 0.05, np.array([cx, cy]) - nrm * L * 0.4 + fwd * L * 0.05
            t1, t2 = tail + nrm * L * 0.16, tail - nrm * L * 0.16
            cv2.line(img, ai(tail - fwd * L * 2.5), ai(tail), (240, 240, 244), 1, cv2.LINE_AA)
            cv2.line(img, ai(tail), ai(nose), (226, 226, 232), 2, cv2.LINE_AA)
            cv2.line(img, ai(w1), ai(w2), (214, 214, 222), 2, cv2.LINE_AA)
            cv2.line(img, ai(t1), ai(t2), (214, 214, 222), 1, cv2.LINE_AA)
            pts = np.array([nose, tail, w1, w2, t1, t2])
        else:                                                  # soldier / intruder (stick figure)
            h = a.size
            walk = math.sin(a.phase) * h * 0.14
            col = (70, 150, 85) if a.cls == "soldier" else (90, 110, 175)
            head, hip, sh, foot_y = (cx, cy - h * 0.38), (cx, cy + h * 0.05), (cx, cy - h * 0.25), cy + h * 0.5
            cv2.circle(img, ai(head), max(2, int(h * 0.10)), col, -1, cv2.LINE_AA)
            cv2.line(img, ai(sh), ai(hip), col, 3, cv2.LINE_AA)
            cv2.line(img, ai(hip), ai((cx - walk, foot_y)), col, 2, cv2.LINE_AA)
            cv2.line(img, ai(hip), ai((cx + walk, foot_y)), col, 2, cv2.LINE_AA)
            cv2.line(img, ai(sh), ai((cx + walk * 0.8, cy - h * 0.02)), col, 2, cv2.LINE_AA)
            cv2.line(img, ai(sh), ai((cx - walk * 0.8, cy - h * 0.02)), col, 2, cv2.LINE_AA)
            if a.cls == "soldier":                             # rifle silhouette
                cv2.line(img, ai((cx - 4, cy - h * 0.08)), ai((cx + 12, cy - h * 0.20)), (35, 55, 40), 2, cv2.LINE_AA)
            pts = np.array([[cx - h * 0.22, cy - h * 0.48], [cx + h * 0.22, cy + h * 0.5]])
        return self._bbox(pts)

    # -- main API -----------------------------------------------------------
    def read(self) -> Optional[Packet]:
        dt = 1.0 / self.fps
        self._schedule()
        for a in self.actors:
            self._advance(a, dt)
        self.actors = [a for a in self.actors if not self._expired(a)]
        frame = self._render_background()
        truth = []
        for a in self.actors:
            x1, y1, x2, y2 = self._draw(frame, a)
            if x2 < 0 or y2 < 0 or x1 > self.W or y1 > self.H:
                continue
            truth.append({"id": a.id, "cls": a.cls,
                          "bbox": (max(0.0, x1), max(0.0, y1), min(self.W - 1.0, x2), min(self.H - 1.0, y2))})
        self.frame_idx += 1
        return frame, {"frame_idx": self.frame_idx, "truth": truth, "synthetic": True, "t": self.frame_idx / self.fps}
