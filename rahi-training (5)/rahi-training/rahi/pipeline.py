"""Video -> tracked vehicles -> incident events (JSONL) + short evidence clips.

  python -m rahi.pipeline --video a.mp4 b.mp4 --camera cam_demo \
      --weights yolov8s.pt --out runs/demo
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import cv2
import yaml

from .events import Config, Det, EventEngine, Lane
from .viz import draw_overlay, flagged_label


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


class CameraMotion:
    """Estimates cumulative camera translation (px) vs frame 0 from background features.
    Subtracting it makes parked cars stationary again when the camera shakes or drifts."""

    def __init__(self):
        import cv2
        self.cv2, self.prev, self.cum, self.max = cv2, None, np.zeros(2), 0.0

    def update(self, frame, boxes):
        cv2 = self.cv2
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev is not None:
            mask = np.full(g.shape, 255, np.uint8)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(mask, (int(x1) - 6, int(y1) - 6), (int(x2) + 6, int(y2) + 6), 0, -1)
            p0 = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 8, mask=mask)
            if p0 is not None and len(p0) >= 10:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None)
                ok = st.ravel() == 1
                if ok.sum() >= 10:
                    self.cum = self.cum + np.median((p1[ok] - p0[ok]).reshape(-1, 2), axis=0)
                    self.max = max(self.max, float(np.hypot(*self.cum)))
        self.prev = g
        return self.cum


def run_video(video, camera, cfg_path, weights, out_dir: Path, conf=0.3, imgsz=960, device=None, stabilize=True, max_seconds=None):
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
    motion = CameraMotion() if stabilize else None
    stream = model.track(source=str(video), stream=True, persist=True, tracker="bytetrack.yaml",
                         conf=conf, imgsz=imgsz, classes=ids, device=device, verbose=False)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(stream):
        t = k / fps
        if max_seconds and t > max_seconds:
            break
        raw = r.boxes.xyxy.tolist() if r.boxes is not None else []
        sh = motion.update(r.orig_img, raw) if motion else np.zeros(2)
        has_ids = r.boxes is not None and r.boxes.id is not None
        events, dets, ids = [], [], []
        if has_ids:
            ids = [int(i) for i in r.boxes.id]
            dets = [Det(i, names[int(c)], (b[0] - sh[0], b[1] - sh[1], b[2] - sh[0], b[3] - sh[1]), float(s))
                    for i, c, b, s in zip(ids, r.boxes.cls, raw, r.boxes.conf)]
            events = engine.update(k, t, dets)
        flagged = {i: flagged_label(engine.tracks[i].fired) for i in ids if i in engine.tracks and engine.tracks[i].fired}
        vis = draw_overlay(r.orig_img, lanes, raw if has_ids else [], ids, flagged, sh)  # what the model sees
        rec.push(vis)
        for ev in events:
            stem_ev = f"{stem}_{ev.type}_{ev.track_id}_{int(t)}s"
            clip = rec.start(stem_ev)
            fimg = vis if vis.shape[1] <= 960 else cv2.resize(vis, (960, int(vis.shape[0] * 960 / vis.shape[1])))
            cv2.imwrite(str(frames_dir / f"{stem_ev}.jpg"), fimg, [cv2.IMWRITE_JPEG_QUALITY, 82])
            records.append({"video": Path(video).name, "camera": camera, "type": ev.type, "t": round(t, 2),
                            "frame": k, "confidence": ev.confidence, "severity": ev.severity,
                            "lane": ev.lane_id, "track_id": ev.track_id,
                            "box": [float(ev.box[0] + sh[0]), float(ev.box[1] + sh[1]), float(ev.box[2] + sh[0]), float(ev.box[3] + sh[1])],
                            "clip": clip, "frame_img": str(frames_dir / f"{stem_ev}.jpg"), "details": ev.details})
    rec.close()
    if motion:
        print(f"{Path(video).name}: max camera drift {motion.max:.1f}px")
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
    ap.add_argument("--no-stabilize", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None, help="only process the first N seconds of each video")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "events.jsonl", "w") as f:
        for v in a.video:
            recs = run_video(v, a.camera, a.config, a.weights, out, a.conf, a.imgsz, a.device, not a.no_stabilize, a.max_seconds)
            for r in recs:
                f.write(json.dumps(r) + "\n")
            print(f"{v}: {len(recs)} events")


if __name__ == "__main__":
    main()
