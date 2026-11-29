"""Package a pipeline run for the Rahi app: re-encode clips to browser-friendly H.264 and write events.jsonl.

  python tools/prepare_replay.py --events runs/lanes/events.jsonl --out app/data/replay
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--events", required=True)
ap.add_argument("--out", default="app/data/replay")
ap.add_argument("--report", default=None, help="eval_report.json from eval/evaluate.py --out")
a = ap.parse_args()
out = Path(a.out)
(out / "clips").mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(a.events) if l.strip()]
for r in rows:
    src = Path(r.get("clip") or "")
    if src.is_file():
        dst = out / "clips" / src.name
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vcodec", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            shutil.copy(src, dst)
        r["clip"] = src.name
with open(out / "events.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
if a.report and Path(a.report).is_file():
    shutil.copy(a.report, out / "eval_report.json")
print(f"{len(rows)} events -> {out}")
