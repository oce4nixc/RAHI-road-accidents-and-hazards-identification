"""Run the detector on sample images or frames and save annotated pictures for the app's 'Detector samples' view.

  python tools/detector_samples.py --videos videos_eval/*.mp4 --weights $W --out app/data/replay
  python tools/detector_samples.py --images path/to/images --weights $W --out app/data/replay
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--images", nargs="*", default=[], help="image files or folders")
ap.add_argument("--videos", nargs="*", default=[], help="videos to sample frames from (at 15%%, 50%%, 85%%)")
ap.add_argument("--weights", default="yolov8s.pt")
ap.add_argument("--out", default="app/data/replay")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--conf", type=float, default=0.3)
ap.add_argument("--imgsz", type=int, default=960)
a = ap.parse_args()
from ultralytics import YOLO  # noqa: E402

out = Path(a.out) / "images"
out.mkdir(parents=True, exist_ok=True)
sources = []  # (name, ndarray)
for p in a.images:
    pp = Path(p)
    for f in (sorted(pp.glob("*.jpg")) + sorted(pp.glob("*.png")) if pp.is_dir() else [pp]):
        img = cv2.imread(str(f))
        if img is not None:
            sources.append((f.stem, img))
for v in a.videos:
    cap = cv2.VideoCapture(v)
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    for frac in (0.15, 0.5, 0.85):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ok, img = cap.read()
        if ok:
            sources.append((f"{Path(v).stem}_{int(frac * 100)}", img))
    cap.release()
step = max(len(sources) // a.n, 1)
model, items = YOLO(a.weights), []
for name, img in sources[::step][:a.n]:
    res = model.predict(img, conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
    vis = res.plot(line_width=2)
    if vis.shape[1] > 960:
        vis = cv2.resize(vis, (960, int(vis.shape[0] * 960 / vis.shape[1])))
    cv2.imwrite(str(out / f"{name}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 82])
    counts = Counter(model.names[int(c)] for c in res.boxes.cls)
    items.append({"image": f"{name}.jpg", "name": name, "total": int(sum(counts.values())), "counts": dict(counts)})
(Path(a.out) / "images.json").write_text(json.dumps({"weights": Path(a.weights).name, "items": items}))
print(f"{len(items)} annotated images -> {out}")
