"""Thumbnails + short previews for every video, so the app can show the footage and how the model scored it.

  python tools/make_gallery.py --videos videos_eval/*.mp4 --scores runs/clf/video_scores.json \
      --splits runs/clf/splits.json --out app/data/replay
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--videos", nargs="+", required=True)
ap.add_argument("--scores", default=None, help="video_scores.json from tools/classify_videos.py")
ap.add_argument("--splits", default=None, help="splits.json from train/train_accident_clf.py")
ap.add_argument("--out", default="app/data/replay")
ap.add_argument("--preview-seconds", type=float, default=8)
a = ap.parse_args()
out = Path(a.out)
(out / "gallery").mkdir(parents=True, exist_ok=True)
scores = json.loads(Path(a.scores).read_text()) if a.scores and Path(a.scores).is_file() else {}
splits = json.loads(Path(a.splits).read_text()) if a.splits and Path(a.splits).is_file() else {}
items = []
for v in a.videos:
    stem = Path(v).stem
    cap = cv2.VideoCapture(v)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 25.0
    dur = n / fps if n else 0.0
    sc = scores.get(stem, {})
    focus = sc.get("t_first") if sc.get("t_first") is not None else dur * 0.3
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(focus * fps))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        continue
    frame = cv2.resize(frame, (480, int(frame.shape[0] * 480 / frame.shape[1])))
    cv2.imwrite(str(out / "gallery" / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    start = max(focus - a.preview_seconds / 2, 0)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{a.preview_seconds}", "-i", str(v), "-an",
                    "-vf", "scale=480:-2", "-vcodec", "libx264", "-crf", "28", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(out / "gallery" / f"{stem}.mp4")], check=True)
    items.append({"stem": stem, "video": Path(v).name, "label": "accident" if stem.startswith("accident") else "normal" if stem.startswith("normal") else None,
                  "split": splits.get(stem), "duration_s": round(dur, 1), "score": sc.get("score"), "flagged": sc.get("flagged"),
                  "threshold": sc.get("threshold"), "t_first": sc.get("t_first"), "preview_start_s": round(start, 1),
                  "timeline": sc.get("timeline"), "thumb": f"{stem}.jpg", "preview": f"{stem}.mp4"})
(out / "videos.json").write_text(json.dumps(items))
print(f"{len(items)} videos -> {out}/videos.json")
