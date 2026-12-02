"""
Multi-object tracker
====================
ByteTrack-style two-stage association + constant-velocity Kalman filter +
a kinematic/aspect verification stage that separates birds from drones.

Why not plain IoU?  A 10 px drone moving 3 px/frame has IoU ~0 with its own
previous box, so we associate on *normalised centre distance* (gated by target
size) which stays stable for tiny objects. The two-stage ByteTrack logic is
kept: high-confidence detections match first, low-confidence ones then rescue
tracks that would otherwise be dropped (partial occlusion, haze, fog).
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import settings as cfg
from config.settings import TrackerConfig
from src.detector import Detection


# ==========================================================================
# Kalman filter (state = [x, y, vx, vy])
# ==========================================================================
class KalmanCV:
    def __init__(self, cx: float, cy: float, sigma_a: float, sigma_z: float):
        self.x = np.array([cx, cy, 0.0, 0.0])
        self.P = np.diag([sigma_z ** 2, sigma_z ** 2, 400.0, 400.0])
        self.sigma_a = sigma_a
        self.R = np.eye(2) * sigma_z ** 2
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def _fq(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * self.sigma_a ** 2
        Q = np.zeros((4, 4))
        for ax in (0, 1):
            Q[np.ix_([ax, ax + 2], [ax, ax + 2])] = q
        return F, Q

    def predict(self, dt: float) -> None:
        F, Q = self._fq(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray) -> None:
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def project(self, n: int, dt: float) -> np.ndarray:
        """Forecast the next n positions (does not mutate the filter)."""
        F, _ = self._fq(dt)
        x, out = self.x.copy(), []
        for _ in range(n):
            x = F @ x
            out.append(x[:2].copy())
        return np.array(out)


# ==========================================================================
# Track
# ==========================================================================
class Track:
    def __init__(self, tid: int, det: Detection, cfg: TrackerConfig, frame: int):
        self.id = tid
        self.cfg = cfg
        self.kf = KalmanCV(det.cx, det.cy, cfg.kalman_sigma_a, cfg.kalman_sigma_z)
        self.w, self.h = det.w, det.h
        self.conf = det.conf
        self.votes: Dict[str, float] = {det.cls_name: det.conf}
        self.hits = 1
        self.age = 1
        self.tsu = 0                 # time since last update (frames)
        self.confirmed = False
        self.born_frame = frame
        self.trail: Deque[Tuple[float, float]] = deque(maxlen=cfg.trail_len)
        self.trail.append((det.cx, det.cy))
        self.aspect_hist: Deque[float] = deque(maxlen=24)
        self.aspect_hist.append(det.w / det.h)
        self.heading_hist: Deque[float] = deque(maxlen=24)
        self.cls = det.cls_name
        self.bird_score = 0.0
        self.verified = False
        self.prev_cls = self.cls
        self.tactical = self.cls      # resolved tactical class (set by AffiliationResolver)

    # -- filter steps -------------------------------------------------------
    def predict(self, dt: float) -> None:
        self.kf.predict(dt)
        self.age += 1
        self.tsu += 1

    def update(self, det: Detection) -> None:
        self.kf.update(np.array([det.cx, det.cy]))
        self.w = 0.7 * self.w + 0.3 * det.w
        self.h = 0.7 * self.h + 0.3 * det.h
        self.conf = det.conf
        for k in self.votes:
            self.votes[k] *= 0.92          # exponential forgetting
        self.votes[det.cls_name] = self.votes.get(det.cls_name, 0.0) + det.conf
        self.aspect_hist.append(det.w / det.h)
        self.hits += 1
        self.tsu = 0
        if self.hits >= self.cfg.min_hits:
            self.confirmed = True

    def record(self) -> None:
        """Append the (possibly coasting) filtered position to the trail."""
        self.trail.append((float(self.kf.x[0]), float(self.kf.x[1])))
        if self.speed_px > 10:
            self.heading_hist.append(self.heading_deg)

    # -- derived kinematics -------------------------------------------------
    @property
    def center(self) -> Tuple[float, float]:
        return float(self.kf.x[0]), float(self.kf.x[1])

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.x[2:4].copy()

    @property
    def speed_px(self) -> float:
        return float(np.linalg.norm(self.kf.x[2:4]))

    @property
    def heading_deg(self) -> float:
        """Compass-style heading: 0 = up/north, clockwise."""
        vx, vy = self.kf.x[2], self.kf.x[3]
        return float((np.degrees(np.arctan2(vx, -vy))) % 360.0)

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        cx, cy = self.center
        return cx - self.w / 2, cy - self.h / 2, cx + self.w / 2, cy + self.h / 2

    @property
    def coasting(self) -> bool:
        return self.tsu > 0

    def predicted_path(self, horizon_s: float, dt: float, n: int = 12) -> np.ndarray:
        step = max(dt, horizon_s / n)
        return self.kf.project(n, step)

    def ghost_positions(self, offsets_s) -> np.ndarray:
        """Kalman-forecast centre at each future time offset (seconds), shape (k, 2).

        Constant-velocity extrapolation of the filtered state: x(t+τ) = x + v·τ.
        """
        c = self.kf.x[:2]
        v = self.kf.x[2:4]
        return np.array([c + v * float(o) for o in offsets_s])

    def predict_breach(self, zone, horizon_s: float, step_s: float = 0.05):
        """First time the forecast path enters the protected zone circle.

        Returns (eta_seconds, (x, y)) or None if no breach inside the horizon
        (or the target is already inside / stationary).
        """
        zx, zy, zr = zone
        c = self.kf.x[:2]
        v = self.kf.x[2:4]
        if np.linalg.norm(c - np.array([zx, zy])) <= zr:
            return None
        if np.linalg.norm(v) < 5.0:
            return None
        for k in range(1, int(horizon_s / step_s) + 1):
            tau = k * step_s
            p = c + v * tau
            if np.hypot(p[0] - zx, p[1] - zy) <= zr:
                return tau, (float(p[0]), float(p[1]))
        return None


# ==========================================================================
# Verification stage: drone vs bird
# ==========================================================================
class TrackVerifier:
    """Fuses class votes with wing-beat (aspect-ratio) and heading-jitter cues."""

    def __init__(self, min_hits: int):
        self.min_hits = min_hits

    def evaluate(self, t: Track) -> Tuple[str, float, bool]:
        total = sum(t.votes.values())
        if total <= 0:
            return "unknown", 0.0, False
        top = max(t.votes, key=t.votes.get)

        ar = np.array(t.aspect_hist)
        ar_cv = float(ar.std() / (ar.mean() + 1e-6)) if len(ar) >= 6 else 0.0
        hd = np.array(t.heading_hist)
        if len(hd) >= 6:
            d = np.abs((np.diff(hd) + 180.0) % 360.0 - 180.0)
            jitter = float(d.mean())
        else:
            jitter = 0.0
        score = 0.5 * min(ar_cv / 0.40, 1.0) + 0.5 * min(jitter / 5.0, 1.0)

        bird_frac = t.votes.get(cfg.BIRD_CLUTTER, 0.0) / total
        drone_frac = t.votes.get(cfg.HOSTILE_UAV, 0.0) / total
        if top == cfg.HOSTILE_UAV and bird_frac > 0.30 and score > 0.50:
            top = cfg.BIRD_CLUTTER
        elif top == cfg.BIRD_CLUTTER and drone_frac > 0.30 and score < 0.25:
            top = cfg.HOSTILE_UAV
        return top, float(score), t.hits >= self.min_hits


# ==========================================================================
# ByteTrack-lite
# ==========================================================================
class ByteTrackLite:
    def __init__(self, cfg: Optional[TrackerConfig] = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: List[Track] = []
        self.verifier = TrackVerifier(self.cfg.verify_min_hits)
        self._next_id = 1
        self.frame = 0
        self.lost_ids: List[int] = []     # confirmed tracks dropped this frame

    def reset(self) -> None:
        self.tracks, self._next_id, self.frame, self.lost_ids = [], 1, 0, []

    # -- association --------------------------------------------------------
    def _associate(self, tracks: List[Track], dets: List[Detection]):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        T = np.array([t.kf.x[:2] for t in tracks])
        D = np.array([[d.cx, d.cy] for d in dets])
        dist = np.linalg.norm(T[:, None, :] - D[None, :, :], axis=2)
        gate = np.array([self.cfg.gate_base_px + self.cfg.gate_size_mult * max(t.w, t.h)
                         for t in tracks])[:, None]
        cost = np.where(dist / gate <= 1.0, dist / gate, 1e3)
        rows, cols = linear_sum_assignment(cost)
        matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= 1.0]
        mt, md = {m[0] for m in matches}, {m[1] for m in matches}
        return (matches,
                [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    # -- main update --------------------------------------------------------
    def update(self, dets: List[Detection], dt: float, high_thresh: Optional[float] = None) -> List[Track]:
        high_thr = high_thresh if high_thresh is not None else self.cfg.high_thresh
        self.frame += 1
        self.lost_ids = []
        for t in self.tracks:
            t.predict(dt)

        high = [d for d in dets if d.conf >= high_thr]
        low = [d for d in dets if d.conf < high_thr]

        # stage 1: confident detections vs every track (incl. coasting)
        m1, ut1, ud1 = self._associate(self.tracks, high)
        for ti, di in m1:
            self.tracks[ti].update(high[di])

        # stage 2: low-confidence detections rescue recently-seen tracks
        rem = [self.tracks[i] for i in ut1 if self.tracks[i].tsu <= 2]
        m2, _, _ = self._associate(rem, low)
        for ti, di in m2:
            rem[ti].update(low[di])

        # spawn tentative tracks from leftover confident detections
        for di in ud1:
            d = high[di]
            if d.conf >= self.cfg.new_track_thresh:
                self.tracks.append(Track(self._next_id, d, self.cfg, self.frame))
                self._next_id += 1

        # prune
        keep: List[Track] = []
        for t in self.tracks:
            if not t.confirmed and t.tsu > 2:
                continue
            if t.tsu > self.cfg.max_age:
                if t.confirmed:
                    self.lost_ids.append(t.id)
                continue
            keep.append(t)
        self.tracks = keep

        out: List[Track] = []
        for t in self.tracks:
            t.record()
            t.prev_cls = t.cls
            t.cls, t.bird_score, t.verified = self.verifier.evaluate(t)
            if t.confirmed:
                out.append(t)
        return out
