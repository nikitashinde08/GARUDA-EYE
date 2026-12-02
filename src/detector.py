"""
Detection core
==============
* Detection           - box + class + confidence container.
* canon_label()       - maps any model label onto the GARUDA-EYE tactical taxonomy.
* UltralyticsDetector - YOLOv8 / RT-DETR wrapper (PyTorch .pt, ONNX .onnx or OpenVINO
                        folder) with optional SAHI-style tiling and live latency stats.
* export_model()      - export helper (ONNX / OpenVINO) used by scripts/export_model.py.
* AffiliationResolver - FALLBACK / DEMO rules that turn generic AIRCRAFT / PERSON tracks
                        into HOSTILE_JET / FRIENDLY_AIRCRAFT and SUSPICIOUS_PERSON /
                        FRIENDLY_SOLDIER when no custom-trained weights are loaded.
* SimulatedDetector   - noisy oracle for the synthetic scene (works with zero weights).

TACTICAL CLASSES
----------------
HOSTILE_UAV, HOSTILE_JET, FRIENDLY_AIRCRAFT, FRIENDLY_SOLDIER, SUSPICIOUS_PERSON, BIRD_CLUTTER.

Mapping rules (see config/settings.py):
  1. Custom weights whose class names match the taxonomy (or an alias such as 'drone',
     'enemy_jet', 'soldier', 'intruder') are used directly - no fallback rules needed.
  2. Stock COCO weights: bird -> BIRD_CLUTTER, kite -> HOSTILE_UAV (proxy), airplane -> generic
     AIRCRAFT, person -> generic PERSON.
  3. Generic AIRCRAFT is resolved by speed: faster than JET_SPEED_FRAC_S of the frame width per
     second -> HOSTILE_JET, otherwise FRIENDLY_AIRCRAFT (policy can force all-friendly/hostile).
  4. Generic PERSON is resolved by position: inside an enabled danger zone -> SUSPICIOUS_PERSON,
     outside -> FRIENDLY_SOLDIER (policy can force all-friendly/suspicious).
Affiliation is NOT visible in pixels; rules 3-4 are demo heuristics, not real IFF.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import settings as cfg


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_name: str

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def w(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)


class BaseDetector(ABC):
    name = "base"
    last_latency_ms = 0.0
    avg_latency_ms = 0.0
    runtime = "PYTORCH"

    @abstractmethod
    def detect(self, frame: np.ndarray, meta: Optional[Dict[str, Any]] = None,
               floor: float = cfg.DETECTOR_FLOOR) -> List[Detection]:
        ...

    def _note_latency(self, ms: float) -> None:
        self.last_latency_ms = ms
        self.avg_latency_ms = ms if self.avg_latency_ms == 0 else 0.9 * self.avg_latency_ms + 0.1 * ms


# ==========================================================================
# Label mapping
# ==========================================================================
def canon_label(label: str) -> Optional[str]:
    """Model label -> taxonomy class (tactical or generic AIRCRAFT/PERSON), or None to ignore."""
    l = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    up = l.upper()
    if up in cfg.RAW_CLASSES:
        return up
    if l in cfg.LABEL_ALIASES:
        return cfg.LABEL_ALIASES[l]
    if l in cfg.COCO_PROXY_MAP:
        return cfg.COCO_PROXY_MAP[l]
    if "drone" in l or "uav" in l or "quad" in l:
        return cfg.HOSTILE_UAV
    return None


def slice_boxes(width: int, height: int, size: int, overlap: float) -> List[Tuple[int, int, int, int]]:
    """Overlapping (x0, y0, x1, y1) windows covering the frame (SAHI-style)."""
    step = max(1, int(size * (1.0 - overlap)))

    def axis(n: int) -> List[int]:
        if n <= size:
            return [0]
        pts = list(range(0, n - size + 1, step))
        if pts[-1] + size < n:
            pts.append(n - size)
        return pts

    return [(x, y, min(x + size, width), min(y + size, height)) for y in axis(height) for x in axis(width)]


# ==========================================================================
# Export helpers (ONNX / OpenVINO)
# ==========================================================================
def export_model(weights: str, fmt: str = "onnx", imgsz: int = 960, half: bool = False,
                 simplify: bool = True, dynamic: bool = False) -> str:
    """Export a YOLOv8 / RT-DETR .pt file. Returns the path of the exported artefact.

    fmt: 'onnx' (CPU via onnxruntime) or 'openvino' (Intel CPU/iGPU; returns the *_openvino_model dir).
    Static shapes (dynamic=False) are fastest; the exported model must then be run at the same imgsz.
    """
    from ultralytics import RTDETR, YOLO
    wp = Path(weights)
    if not wp.exists() and (cfg.WEIGHTS_DIR / wp.name).exists():
        wp = cfg.WEIGHTS_DIR / wp.name
    model = (RTDETR if "rtdetr" in wp.name.lower() else YOLO)(str(wp))
    out = model.export(format=fmt, imgsz=imgsz, half=half, simplify=simplify, dynamic=dynamic)
    return str(out)


def find_exported(weights: str) -> Dict[str, str]:
    """Look next to a .pt file for exported siblings: {'onnx': path, 'openvino': dir}."""
    wp = Path(weights)
    found = {}
    if wp.with_suffix(".onnx").exists():
        found["onnx"] = str(wp.with_suffix(".onnx"))
    ov = wp.parent / f"{wp.stem}_openvino_model"
    if ov.exists():
        found["openvino"] = str(ov)
    return found


# ==========================================================================
# Real detector: YOLOv8 / RT-DETR
# ==========================================================================
class UltralyticsDetector(BaseDetector):
    def __init__(self, backend: str = "yolov8", weights: Optional[str] = None, imgsz: int = 960,
                 use_sahi: bool = False, slice_size: int = 640, overlap: float = 0.25,
                 full_pass: bool = True, device: Optional[str] = None):
        from ultralytics import RTDETR, YOLO

        self.backend = backend
        self.imgsz = imgsz
        self.use_sahi = use_sahi
        self.slice_size = slice_size
        self.overlap = overlap
        self.full_pass = full_pass

        default = {"yolov8": "yolov8s.pt", "rtdetr": "rtdetr-l.pt"}[backend]
        wp = Path(weights) if weights else Path(default)
        if not wp.exists() and (cfg.WEIGHTS_DIR / wp.name).exists():
            wp = cfg.WEIGHTS_DIR / wp.name
        suffix = wp.suffix.lower()
        self.runtime = "ONNX" if suffix == ".onnx" else ("OPENVINO" if wp.is_dir() or "openvino" in wp.name.lower()
                                                         else "PYTORCH")
        self.weights_path = str(wp)
        # Ultralytics auto-downloads official names; .onnx / OpenVINO folders load through the same API.
        self.model = (RTDETR if backend == "rtdetr" and self.runtime == "PYTORCH" else YOLO)(str(wp))
        self.device = device or self._pick_device()
        self._cls_map = {int(i): canon_label(n) for i, n in self.model.names.items()}
        self.custom_taxonomy = any(v in cfg.TACTICAL_CLASSES and v not in (cfg.BIRD_CLUTTER, cfg.HOSTILE_UAV)
                                   for v in self._cls_map.values())
        tag = {"yolov8": "YOLOv8", "rtdetr": "RT-DETR"}[backend]
        self.name = f"{tag}-{self.runtime}{'+SAHI' if use_sahi else ''}"
        self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device=self.device, verbose=False)

    def _pick_device(self) -> str:
        if self.runtime != "PYTORCH":
            return "cpu"
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def _predict_full(self, frame: np.ndarray, floor: float):
        r = self.model.predict(frame, conf=floor, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        return self._parse(r, 0, 0)

    def _predict_sliced(self, frame: np.ndarray, floor: float):
        H, W = frame.shape[:2]
        wins = slice_boxes(W, H, self.slice_size, self.overlap)
        tiles = [frame[y0:y1, x0:x1] for (x0, y0, x1, y1) in wins]
        results = self.model.predict(tiles, conf=floor, imgsz=self.slice_size, device=self.device, verbose=False)
        out = []
        for r, (x0, y0, _, _) in zip(results, wins):
            out += self._parse(r, x0, y0)
        if self.full_pass:
            out += self._predict_full(frame, floor)
        return out

    def _parse(self, r, ox: int, oy: int):
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        rows = []
        for b, c, k in zip(xyxy, conf, cls):
            name = self._cls_map.get(int(k))
            if name:
                rows.append((b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy, float(c), name))
        return rows

    def detect(self, frame, meta=None, floor: float = cfg.DETECTOR_FLOOR) -> List[Detection]:
        t0 = time.perf_counter()
        rows = self._predict_sliced(frame, floor) if self.use_sahi else self._predict_full(frame, floor)
        dets: List[Detection] = []
        if rows:
            dets = _nms_rows(rows, 0.5)
        self._note_latency((time.perf_counter() - t0) * 1000)
        return dets


def _nms_rows(rows, iou_thr: float) -> List[Detection]:
    """Class-aware NMS in pure numpy (no torch needed, so ONNX-only installs work)."""
    out: List[Detection] = []
    for name in {r[5] for r in rows}:
        grp = sorted([r for r in rows if r[5] == name], key=lambda r: -r[4])
        keep: List[tuple] = []
        for r in grp:
            ok = True
            for k in keep:
                ix1, iy1, ix2, iy2 = max(r[0], k[0]), max(r[1], k[1]), min(r[2], k[2]), min(r[3], k[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = (r[2] - r[0]) * (r[3] - r[1]) + (k[2] - k[0]) * (k[3] - k[1]) - inter
                if union > 0 and inter / union > iou_thr:
                    ok = False
                    break
            if ok:
                keep.append(r)
        out += [Detection(*k[:4], k[4], k[5]) for k in keep]
    return out


# ==========================================================================
# Affiliation resolver (fallback / demo rules)
# ==========================================================================
class AffiliationResolver:
    """Sets `track.tactical` for every confirmed track.

    Tracks already carrying a tactical class (custom weights) pass through untouched.
    Generic AIRCRAFT / PERSON tracks are resolved with the demo rules documented above.
    Latches prevent per-frame flicker: a jet stays hostile once the speed rule has fired,
    and a person stays suspicious until clearly outside the zone (8 px hysteresis).
    """

    def __init__(self):
        self._hostile_air: set = set()
        self._susp: set = set()

    def reset(self) -> None:
        self._hostile_air.clear()
        self._susp.clear()

    @staticmethod
    def _signed_dist(poly: np.ndarray, pt: Tuple[float, float]) -> float:
        return float(cv2.pointPolygonTest(poly.reshape(-1, 1, 2).astype(np.float32), (float(pt[0]), float(pt[1])), True))

    def resolve(self, tracks: Sequence, zones: Sequence[cfg.DangerZone], size: Tuple[int, int],
                aircraft_policy: str = cfg.IFF_AIRCRAFT_POLICIES[0],
                person_policy: str = cfg.PERSON_POLICIES[0]) -> None:
        W, H = size
        polys = [z.px_polygon(W, H) for z in zones]
        live = set()
        for t in tracks:
            live.add(t.id)
            raw = t.cls
            if raw in cfg.TACTICAL_CLASSES:
                t.tactical = raw
            elif raw == cfg.RAW_AIRCRAFT:
                t.tactical = self._aircraft(t, W, aircraft_policy)
            elif raw == cfg.RAW_PERSON:
                t.tactical = self._person(t, polys, person_policy)
            else:
                t.tactical = "unknown"
        self._hostile_air &= live
        self._susp &= live

    def _aircraft(self, t, W: int, policy: str) -> str:
        if policy == "ALL FRIENDLY":
            return cfg.FRIENDLY_AIRCRAFT
        if policy == "ALL HOSTILE":
            return cfg.HOSTILE_JET
        if t.id not in self._hostile_air and t.hits >= cfg.JET_MIN_HITS \
                and t.speed_px >= cfg.JET_SPEED_FRAC_S * W:
            self._hostile_air.add(t.id)
        if t.id not in self._hostile_air and t.hits < cfg.JET_DECIDE_HITS:
            return cfg.RAW_AIRCRAFT          # speed estimate not converged yet: stay unresolved
        return cfg.HOSTILE_JET if t.id in self._hostile_air else cfg.FRIENDLY_AIRCRAFT

    def _person(self, t, polys: List[np.ndarray], policy: str) -> str:
        if policy == "ALL FRIENDLY":
            return cfg.FRIENDLY_SOLDIER
        if policy == "ALL SUSPICIOUS":
            return cfg.SUSPICIOUS_PERSON
        x1, y1, x2, y2 = t.bbox
        foot = (0.5 * (x1 + x2), y2)                       # ground contact point
        best = max((self._signed_dist(p, foot) for p in polys), default=-1e9)
        thr = -8.0 if t.id in self._susp else 0.0
        if best >= thr:
            self._susp.add(t.id)
        else:
            self._susp.discard(t.id)
        return cfg.SUSPICIOUS_PERSON if t.id in self._susp else cfg.FRIENDLY_SOLDIER


# ==========================================================================
# Demo detector for the synthetic scene
# ==========================================================================
# Ground-truth label of the simulator -> label a stock detector would emit.
_TRUTH_TO_RAW = {
    "drone": cfg.HOSTILE_UAV, "bird": cfg.BIRD_CLUTTER,
    "jet": cfg.RAW_AIRCRAFT, "friendly_ac": cfg.RAW_AIRCRAFT,
    "soldier": cfg.RAW_PERSON, "intruder": cfg.RAW_PERSON,
}


class SimulatedDetector(BaseDetector):
    """Noisy oracle: uses the simulator's ground truth, then degrades it."""

    name = "SIM-ORACLE"
    runtime = "SIMULATED"

    def __init__(self, seed: int = 11, miss_base: float = 0.04):
        self.rng = np.random.default_rng(seed)
        self.miss_base = miss_base

    def detect(self, frame, meta=None, floor: float = cfg.DETECTOR_FLOOR) -> List[Detection]:
        t0 = time.perf_counter()
        meta = meta or {}
        truth = meta.get("truth") or []
        vis = float(meta.get("visibility", 1.0))
        rng = self.rng
        H, W = frame.shape[:2]
        dets: List[Detection] = []

        for t in truth:
            x1, y1, x2, y2 = t["bbox"]
            w, h = x2 - x1, y2 - y1
            if rng.random() < self.miss_base + 0.30 * (1 - vis):
                continue
            cls = _TRUTH_TO_RAW.get(t["cls"], cfg.HOSTILE_UAV)
            if cls == cfg.HOSTILE_UAV and rng.random() < 0.05 + 0.10 * (1 - vis):
                cls = cfg.BIRD_CLUTTER                     # morphological confusion
            elif cls == cfg.BIRD_CLUTTER and rng.random() < 0.06 + 0.10 * (1 - vis):
                cls = cfg.HOSTILE_UAV
            m = max(w, h)
            size_pen = 0.18 if m < 10 else (0.08 if m < 14 else 0.0)
            conf = 0.90 - 0.40 * (1 - vis) - size_pen + rng.normal(0, 0.06)
            if cls in (cfg.RAW_AIRCRAFT, cfg.RAW_PERSON):
                conf += 0.05
            conf = float(np.clip(conf, 0.05, 0.99))
            if conf < floor:
                continue
            j = rng.normal(0, 1.2, 4)
            dets.append(Detection(x1 + j[0], y1 + j[1], x2 + j[2], y2 + j[3], conf, cls))

        if rng.random() < 0.02 + 0.12 * (1 - vis):         # clutter false alarms
            s = rng.uniform(8, 14)
            cx, cy = rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.6) * H
            dets.append(Detection(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2,
                                  float(rng.uniform(0.25, 0.55)), cfg.HOSTILE_UAV))
        self._note_latency((time.perf_counter() - t0) * 1000 + 6.0)
        return dets
