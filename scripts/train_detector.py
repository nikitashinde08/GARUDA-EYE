"""
Fine-tune YOLOv8 / RT-DETR for tiny-UAV detection (run on Colab / Kaggle GPU).

1. Convert Anti-UAV / Drone-vs-Bird annotations to YOLO format:
       data/uav/images/{train,val}/*.jpg
       data/uav/labels/{train,val}/*.txt     ->  "<cls> cx cy w h"  (normalised)
   Classes (keep this order):  0 HOSTILE_UAV, 1 BIRD_CLUTTER, 2 HOSTILE_JET, 3 FRIENDLY_AIRCRAFT, 4 FRIENDLY_SOLDIER, 5 SUSPICIOUS_PERSON
2. python scripts/train_detector.py --model yolov8s.pt --data data/uav.yaml
3. Copy runs/detect/train/weights/best.pt  ->  weights/best.pt
   and enter 'weights/best.pt' in the GARUDA-EYE sidebar.

data/uav.yaml template:
    path: data/uav
    train: images/train
    val: images/val
    names: {0: HOSTILE_UAV, 1: BIRD_CLUTTER, 2: HOSTILE_JET, 3: FRIENDLY_AIRCRAFT, 4: FRIENDLY_SOLDIER, 5: SUSPICIOUS_PERSON}
"""
import argparse

from ultralytics import RTDETR, YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8s.pt", help="yolov8s.pt | rtdetr-l.pt | ...")
    ap.add_argument("--data", default="data/uav.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280, help="large imgsz keeps tiny drones resolvable")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    model = (RTDETR if "rtdetr" in a.model else YOLO)(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                mosaic=1.0, scale=0.3, close_mosaic=10, patience=25)
    metrics = model.val()  # mAP@0.5, mAP@0.5:0.95, precision, recall
    print(metrics.box.map50, metrics.box.map)


if __name__ == "__main__":
    main()
