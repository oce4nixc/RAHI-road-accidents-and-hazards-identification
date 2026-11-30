"""Run the trained accident classifier -> collision_suspected events + real evidence clips.

  python tools/classify_videos.py --videos videos_eval/*.mp4 --features features --model models/accident_clf.joblib --out runs/clf
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rahi.collision import window_probs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--videos", nargs="+", required=True)
ap.add_argument("--features", default="features")
ap.add_argument("--model", default="models/accident_clf.joblib")
ap.add_argument("--out", default="runs/clf")
ap.add_argument("--clip-seconds", type=float, default=10)
a = ap.parse_args()
bundle = joblib.load(a.model)
model, thr, k, stride = bundle["model"], bundle["thr"], bundle["k"], bundle["stride"]
fdir, out = Path(a.features), Path(a.out)
(out / "clips").mkdir(parents=True, exist_ok=True)
index = json.loads((fdir / "index.json").read_text())
n, scores = 0, {}
with open(out / "events.jsonl", "w") as f:
    for v in a.videos:
        stem = Path(v).stem
        if stem not in index:
            continue
        probs, starts = window_probs(model, np.load(fdir / f"{stem}.npy"), k, stride)
        hit = np.where(probs >= thr)[0]
        fps = index[stem]["sample_fps"]
        centres = ((starts + k / 2) / fps).round(1).tolist()
        scores[stem] = {"score": round(float(probs.max()), 3), "flagged": bool(len(hit)), "threshold": round(float(thr), 3),
                        "t_first": round(float(centres[hit[0]]), 1) if len(hit) else None,
                        "timeline": {"t": centres, "p": [round(float(x), 3) for x in probs]}}
        if not len(hit):
            continue
        i = hit[0]
        t = float((starts[i] + k / 2) / fps)
        clip = out / "clips" / f"{stem}_collision_{int(t)}s.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(t - a.clip_seconds / 2, 0):.2f}", "-t", f"{a.clip_seconds}",
                        "-i", str(v), "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)], check=True)
        f.write(json.dumps({"video": Path(v).name, "camera": "classifier", "type": "collision_suspected", "t": round(t, 2),
                            "confidence": round(float(probs.max()), 3), "severity": "critical", "lane": "", "clip": str(clip),
                            "details": {"windows_above_threshold": int(len(hit)), "method": "ResNet18 features + MIL logistic regression"}}) + "\n")
        n += 1
(out / "video_scores.json").write_text(json.dumps(scores))
print(f"{n} of {len(a.videos)} videos flagged -> {out}/events.jsonl")
