"""
Benchmark & robustness evaluation
=================================
Runs the *full* GARUDA-EYE pipeline headlessly over the synthetic scene (which supplies exact
ground truth) under several environment / sensor conditions and measures, per condition:

  * precision / recall / F1 per tactical class (track-level, after the affiliation rules),
  * a multi-class confusion matrix (incl. Drone-vs-Bird),
  * end-to-end FPS and detector latency.

IMPORTANT - what the numbers mean: the scene is synthetic. With the SIM-ORACLE detector the
results characterise the tracker + affiliation rules + degradation model, NOT a trained network.
With a real YOLOv8 / RT-DETR detector they show how that model behaves on synthetic frames, which
look different from real footage. For publishable accuracy, evaluate on a real labelled set
(e.g. Anti-UAV, Drone-vs-Bird) and drop the results into data/benchmarks/results.json using the
schema written by `save_results()`; the dashboard shows that file when present.
"""
from __future__ import annotations

import json
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from config import settings as cfg
from src.detector import BaseDetector
from src.pipeline import CounterUASPipeline, RuntimeParams
from src.video_sources import SyntheticSkySource

CONDITIONS: Dict[str, Dict] = {
    "CLEAR (EO)": dict(sensor="EO VISIBLE"),
    "FOG 0.6 (EO)": dict(sensor="EO VISIBLE", fog=0.6),
    "NIGHT-VISION + LOW-LUX": dict(sensor="NIGHT VISION", lowlight=0.7),
    "THERMAL WHITE-HOT + LOW-LUX": dict(sensor="THERMAL WHITE-HOT", lowlight=0.7),
}
TRUTH_TO_TACTICAL = {"drone": cfg.HOSTILE_UAV, "bird": cfg.BIRD_CLUTTER, "jet": cfg.HOSTILE_JET,
                     "friendly_ac": cfg.FRIENDLY_AIRCRAFT, "soldier": cfg.FRIENDLY_SOLDIER,
                     "intruder": cfg.SUSPICIOUS_PERSON}
LABELS = list(cfg.TACTICAL_CLASSES) + ["NONE"]     # NONE = missed (row side) / false alarm (column side)
RESULTS_FILE = cfg.BENCH_DIR / "results.json"
WARMUP_FRAMES = 40


def _match(truth: List[dict], tracks) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy nearest-centre assignment truth <-> track. Returns (pairs, unmatched_truth, unmatched_tracks)."""
    cand = []
    for i, tr in enumerate(truth):
        x1, y1, x2, y2 = tr["bbox"]
        cx, cy, rad = 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(25.0, 1.2 * max(x2 - x1, y2 - y1))
        for j, t in enumerate(tracks):
            d = float(np.hypot(t.center[0] - cx, t.center[1] - cy))
            if d <= rad:
                cand.append((d, i, j))
    cand.sort()
    used_t, used_k, pairs = set(), set(), []
    for d, i, j in cand:
        if i not in used_t and j not in used_k:
            used_t.add(i), used_k.add(j), pairs.append((i, j))
    return (pairs, [i for i in range(len(truth)) if i not in used_t],
            [j for j in range(len(tracks)) if j not in used_k])


def _scores(m: np.ndarray) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    n = len(cfg.TACTICAL_CLASSES)
    for k, cls in enumerate(cfg.TACTICAL_CLASSES):
        tp = m[k, k]
        fp = m[:, k].sum() - tp
        fn = m[k, :].sum() - tp
        if m[k, :].sum() == 0 and m[:, k].sum() == 0:
            continue
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[cls] = {"precision": round(float(pr), 4), "recall": round(float(rc), 4),
                    "f1": round(float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0, 4),
                    "tp": int(tp), "fp": int(fp), "fn": int(fn)}
    tp = sum(m[k, k] for k in range(n))
    fp = sum(m[:, k].sum() - m[k, k] for k in range(n))
    fn = sum(m[k, :].sum() - m[k, k] for k in range(n))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    out["__overall__"] = {"precision": round(float(pr), 4), "recall": round(float(rc), 4),
                          "f1": round(float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0, 4)}
    return out


def run_benchmark(detector_factory: Callable[[], BaseDetector], n_frames: int = 240, seed: int = 21,
                  zones: Optional[Tuple[cfg.DangerZone, ...]] = None,
                  conditions: Optional[Dict[str, Dict]] = None,
                  progress: Optional[Callable[[float, str], None]] = None) -> Dict:
    """Run every condition on an identical scripted scene; returns a JSON-serialisable result dict."""
    zones = zones if zones is not None else tuple(cfg.PRESET_ZONES[z] for z in cfg.DEFAULT_ACTIVE_ZONES)
    conditions = conditions or CONDITIONS
    res: Dict = {"meta": {"frames": n_frames, "seed": seed, "synthetic": True, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "zones": [z.name for z in zones]},
                 "conditions": [], "per_class": {}, "confusion": {}}
    for ci, (name, kw) in enumerate(conditions.items()):
        det = detector_factory()
        src = SyntheticSkySource(scenario="BENCHMARK MIX", seed=seed)
        pl = CounterUASPipeline(src, det)
        params = RuntimeParams(zones=zones, snapshots=False, **kw)
        m = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
        lat: List[float] = []
        t0 = time.perf_counter()
        for f in range(n_frames):
            r = pl.step(params)
            if r is None:
                break
            lat.append(det.last_latency_ms)
            if f < WARMUP_FRAMES:
                continue
            truth = [t for t in (pl.last_meta.get("truth") or [])]
            tracks = [t for t in r.tracks if not t.coasting]
            pairs, miss_t, extra_k = _match(truth, tracks)
            for i, j in pairs:
                row = LABELS.index(TRUTH_TO_TACTICAL[truth[i]["cls"]])
                pred = tracks[j].tactical
                m[row, LABELS.index(pred) if pred in cfg.TACTICAL_CLASSES else len(LABELS) - 1] += 1
            for i in miss_t:
                m[LABELS.index(TRUTH_TO_TACTICAL[truth[i]["cls"]]), len(LABELS) - 1] += 1
            for j in extra_k:
                pred = tracks[j].tactical
                if pred in cfg.TACTICAL_CLASSES:
                    m[len(LABELS) - 1, LABELS.index(pred)] += 1
        wall = max(1e-6, time.perf_counter() - t0)
        sc = _scores(m)
        res["per_class"][name] = sc
        res["confusion"][name] = {"labels": LABELS, "matrix": m.tolist()}
        res["conditions"].append({"condition": name, "fps": round(len(lat) / wall, 2),
                                  "latency_ms": round(float(np.mean(lat)) if lat else 0.0, 2),
                                  "precision": sc["__overall__"]["precision"], "recall": sc["__overall__"]["recall"],
                                  "f1": sc["__overall__"]["f1"], "detector": det.name})
        if progress:
            progress((ci + 1) / len(conditions), name)
    return res


def save_results(res: Dict, path=RESULTS_FILE) -> None:
    path.write_text(json.dumps(res, indent=2))


def load_results(path=RESULTS_FILE) -> Optional[Dict]:
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except (OSError, ValueError):
        return None
