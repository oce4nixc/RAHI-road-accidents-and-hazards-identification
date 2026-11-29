"""Video -> tracked vehicles -> incident events (JSONL) + short evidence clips.

  python -m rahi.pipeline --video a.mp4 b.mp4 --camera cam_demo \
      --weights yolov8s.pt --out runs/demo
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import yaml

from .events import Config, Det, EventEngine, Lane


def load_camera(cfg_path: str, camera: str):
    cfg = yaml.safe_load(open(cfg_path))
    cam = cfg["cameras"][camera]
    lanes = [Lane(l["id"], [tuple(p) for p in l["polygon"]],
                  tuple(l["direction"]) if l.get("direction") else None, l.get("live", True))
             for l in cam["lanes"]]
    thresholds = Config(**{**cfg.get("defaults", {}), **cam.get("thresholds", {})})
    return lanes, thresholds, cfg.get("vehicle_classes", ["car", "motorcycle", "bus", "truck"])


class ClipRecorder:
    """Keeps a rolling pre-roll buffer and writes pre+post seconds around each event."""

    def __init__(self, out_dir: Path, fps: float, pre_s=5.0, post_s=5.0):
        import cv2
        self.cv2, self.dir, self.fps = cv2, out_dir, fps
        self.buf: deque = deque(maxlen=max(int(pre_s * fps), 1))
        self.post, self.pending = int(post_s * fps), []
        out_dir.mkdir(parents=True, exist_ok=True)

    def push(self, frame):
        for p in self.pending[:]:
            p["w"].write(frame)
            p["left"] -= 1
            if p["left"] <= 0:
                p["w"].release()
                self.pending.remove(p)
        self.buf.append(frame)

    def start(self, name: str) -> str:
        h, w = self.buf[-1].shape[:2]
        path = str(self.dir / f"{name}.mp4")
        wr = self.cv2.VideoWriter(path, self.cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        for f in self.buf:
            wr.write(f)
        self.pending.append({"w": wr, "left": self.post})
        return path

    def close(self):
        for p in self.pending:
            p["w"].release()


def run_video(video, camera, cfg_path, weights, out_dir: Path, conf=0.3, imgsz=960, device=None):
    import cv2
    from ultralytics import YOLO

    lanes, cfg, vehicle_names = load_camera(cfg_path, camera)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    model = YOLO(weights)  # fresh model per video so tracker state resets
    names = model.names
    ids = [i for i, n in names.items() if n in vehicle_names] or None
    engine, rec, stem = EventEngine(lanes, cfg), ClipRecorder(out_dir / "clips", fps), Path(video).stem
    records = []
    stream = model.track(source=str(video), stream=True, persist=True, tracker="bytetrack.yaml",
                         conf=conf, imgsz=imgsz, classes=ids, device=device, verbose=False)
    for k, r in enumerate(stream):
        t = k / fps
        rec.push(r.orig_img)
        if r.boxes is None or r.boxes.id is None:
            continue
        dets = [Det(int(i), names[int(c)], tuple(b), float(s)) for i, c, b, s in
                zip(r.boxes.id, r.boxes.cls, r.boxes.xyxy.tolist(), r.boxes.conf)]
        for ev in engine.update(k, t, dets):
            clip = rec.start(f"{stem}_{ev.type}_{ev.track_id}_{int(t)}s")
            records.append({"video": Path(video).name, "camera": camera, "type": ev.type, "t": round(t, 2),
                            "frame": k, "confidence": ev.confidence, "severity": ev.severity,
                            "lane": ev.lane_id, "track_id": ev.track_id, "box": ev.box,
                            "clip": clip, "details": ev.details})
    rec.close()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="+", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--config", default="configs/rahi.yaml")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "events.jsonl", "w") as f:
        for v in a.video:
            recs = run_video(v, a.camera, a.config, a.weights, out, a.conf, a.imgsz, a.device)
            for r in recs:
                f.write(json.dumps(r) + "\n")
            print(f"{v}: {len(recs)} events")


if __name__ == "__main__":
    main()
