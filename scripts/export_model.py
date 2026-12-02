#!/usr/bin/env python3
"""
Export a YOLOv8 / RT-DETR checkpoint for fast CPU / laptop inference (ONNX or OpenVINO) and
optionally benchmark it against the original PyTorch weights.

    python scripts/export_model.py --weights weights/best.pt --format onnx --imgsz 960
    python scripts/export_model.py --weights yolov8s.pt --format openvino --half
    python scripts/export_model.py --weights weights/best.pt --format onnx --benchmark

Then in GARUDA-EYE choose  Inference runtime -> ONNX (or OpenVINO)  - the app finds the exported file
next to the .pt automatically.  Static shapes are fastest, so run the exported model at the SAME
inference size you exported with.
Requires:  pip install ultralytics onnx onnxruntime        (+ openvino for --format openvino)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detector import export_model  # noqa: E402


def bench(path: str, imgsz: int, runs: int) -> float:
    from ultralytics import YOLO
    model = YOLO(path, task="detect")
    img = (np.random.rand(imgsz, imgsz, 3) * 255).astype(np.uint8)
    for _ in range(3):                                     # warm-up
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
    return (time.perf_counter() - t0) / runs * 1000.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--format", default="onnx", choices=["onnx", "openvino"])
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--half", action="store_true", help="FP16 (OpenVINO / GPU); ignored for CPU ONNX")
    ap.add_argument("--dynamic", action="store_true", help="dynamic input shape (slower, allows any size / SAHI tiles)")
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--benchmark", action="store_true", help="compare CPU latency PyTorch vs exported")
    ap.add_argument("--runs", type=int, default=20)
    a = ap.parse_args()

    out = export_model(a.weights, a.format, a.imgsz, a.half, not a.no_simplify, a.dynamic)
    print(f"\nExported -> {out}")
    if a.benchmark:
        base = bench(a.weights, a.imgsz, a.runs)
        fast = bench(out, a.imgsz, a.runs)
        print(f"CPU latency  PyTorch: {base:7.1f} ms ({1000 / base:5.1f} FPS)")
        print(f"CPU latency  {a.format.upper():8s}: {fast:7.1f} ms ({1000 / fast:5.1f} FPS)   speed-up x{base / fast:.2f}")


if __name__ == "__main__":
    main()
