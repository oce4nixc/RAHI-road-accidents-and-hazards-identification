"""Package a pipeline run for the Rahi app: re-encode clips to browser-friendly H.264 and write events.jsonl.

  python tools/prepare_replay.py --events runs/eval/events.jsonl --out app/data/replay \
      --camera-per-video --place-around 28.6139,77.2090 --report runs/eval/eval_report.json

--camera-per-video  treat every video as its own camera (so many dataset clips = many cameras)
--place-around      dataset clips have no GPS: scatter them around LAT,LON and mark them "placeholder"
"""
import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--events", nargs="+", required=True, help="one or more events.jsonl files to merge")
ap.add_argument("--out", default="app/data/replay")
ap.add_argument("--report", nargs="*", default=[], help="eval_report.json files; use name=path to keep several side by side")
ap.add_argument("--camera-per-video", action="store_true")
ap.add_argument("--place-around", default=None, help="LAT,LON for placeholder camera locations")
a = ap.parse_args()
out = Path(a.out)
(out / "clips").mkdir(parents=True, exist_ok=True)
(out / "frames").mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for ev in a.events for l in open(ev) if l.strip()]
for r in rows:
    if a.camera_per_video:
        r["camera"] = Path(r["video"]).stem
    r.setdefault("origin", "recorded")
    src = Path(r.get("clip") or "")
    if src.is_file():
        dst = out / "clips" / src.name
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vcodec", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)
        except (FileNotFoundError, subprocess.CalledProcessError):
            shutil.copy(src, dst)
        r["clip"] = src.name
    fi = Path(r.get("frame_img") or "")
    if fi.is_file():
        shutil.copy(fi, out / "frames" / fi.name)
        r["frame_img"] = fi.name
with open(out / "events.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
if a.place_around:
    lat0, lon0 = (float(x) for x in a.place_around.split(","))
    names = sorted({r["camera"] for r in rows})
    cams = {}
    for i, n in enumerate(names):
        ang, rad = 2 * math.pi * i / max(len(names), 1), 0.03 + 0.012 * (i // 10)
        cams[n] = {"name": n, "lat": round(lat0 + rad * math.sin(ang), 5), "lon": round(lon0 + rad * math.cos(ang), 5), "placeholder": True}
    (out / "cameras.json").write_text(json.dumps(cams, indent=1))
reports = {}
for item in a.report:
    name, _, path = item.partition("=") if "=" in item else ("evaluation", "", item)
    if Path(path or name).is_file():
        reports[name] = json.load(open(path or name))
if len(reports) == 1 and "evaluation" in reports:
    (out / "eval_report.json").write_text(json.dumps(reports["evaluation"], indent=2))
elif reports:
    (out / "eval_report.json").write_text(json.dumps(reports, indent=2))
print(f"{len(rows)} events from {len({r['video'] for r in rows})} videos -> {out}")
