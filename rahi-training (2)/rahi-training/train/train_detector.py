"""Fine-tune a YOLO detector on Indian road classes, then score it on the held-out test split.

  python train/train_detector.py --data data/rahi_detector.yaml --weights yolov8s.pt --epochs 80
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rahi_detector.yaml")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="rahi_det")
    a = ap.parse_args()

    model = YOLO(a.weights)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project="runs/train", name=a.name, patience=20,
                hsv_v=0.5, degrees=0.0, fliplr=0.5, mosaic=1.0, close_mosaic=10)  # strong brightness aug for night/glare
    best = YOLO(f"runs/train/{a.name}/weights/best.pt")
    m = best.val(data=a.data, split="test", imgsz=a.imgsz, device=a.device)
    per_class = {best.names[i]: round(float(v), 3) for i, v in zip(m.ap_class_index, m.box.ap50)}
    report = {"mAP50": round(float(m.box.map50), 3), "mAP50-95": round(float(m.box.map), 3),
              "precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3), "AP50_per_class": per_class}
    Path(f"runs/train/{a.name}/test_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
