import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeBoxes:
    def __init__(self, ids, cls, xyxy, conf):
        self.id, self.cls, self.conf = np.array(ids), np.array(cls), np.array(conf)
        self.xyxy = np.array(xyxy, dtype=float)


class FakeResult:
    def __init__(self, img, boxes):
        self.orig_img, self.boxes = img, boxes


def make_video(path, seconds=14, fps=10, w=640, h=360):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames = []
    for k in range(seconds * fps):
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.line(img, (w // 2, 0), (w // 2, h), (90, 90, 90), 2)
        vw.write(img)
        frames.append(k)
    vw.release()


def test_pipeline_flags_stalled_car_and_draws_evidence(tmp_path, monkeypatch):
    vid = tmp_path / "clip.mp4"
    make_video(vid)

    class FakeYOLO:
        names = {0: "car"}

        def __init__(self, *a, **k):
            pass

        def track(self, source, **k):
            cap = cv2.VideoCapture(source)
            n = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                t = n / 10
                ids, xyxy = [1], [[300, 200, 360, 260]]            # stalled car, never moves
                y = 340 - 30 * t                                   # a moving car in the same lane
                ids.append(2); xyxy.append([310, y - 60, 370, y])
                yield FakeResult(img, FakeBoxes(ids, [0, 0], xyxy, [0.9, 0.9]))
                n += 1

    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("vehicle_classes: []\ncameras:\n  c:\n    lanes:\n      - {id: L1, polygon: [[0,0],[640,0],[640,360],[0,360]], direction: null}\n"
                   "    thresholds: {abnormal_stop_s: 3, stalled_s: 6}\n")
    from rahi.pipeline import run_video
    recs = run_video(vid, "c", str(cfg), "fake.pt", tmp_path / "out", stabilize=False)
    types_ = sorted(r["type"] for r in recs if r["track_id"] == 1)
    assert types_ == ["abnormal_stop", "stalled_vehicle"]
    r = next(r for r in recs if r["type"] == "stalled_vehicle")
    assert Path(r["frame_img"]).is_file() and Path(r["clip"]).exists()
    img = cv2.imread(r["frame_img"])
    assert img is not None and img.shape[1] <= 960
    # the flagged box is drawn in the orange alert colour (BGR ~ 59,104,232)
    assert (np.abs(img.astype(int) - np.array([59, 104, 232])).sum(axis=2) < 40).sum() > 50
