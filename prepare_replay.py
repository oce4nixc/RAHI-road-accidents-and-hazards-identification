"""Evaluate the Rahi event rules on labelled videos and write eval_report.json.

The app's "Model performance" view reads this file from data/replay/eval_report.json.

Simplest use (all videos share one camera/lane config):

    python evaluate.py --accident /content/TAD/test/accident \
                       --normal   /content/TAD/test/normal \
                       --config configs/rahi_test2.yaml --camera cam_demo \
                       --weights yolov8s.pt --out data/replay/eval_report.json

Lane rules depend on camera geometry, so a fair evaluation needs lanes drawn for each
camera. Use a manifest when videos come from different cameras:

    python evaluate.py --manifest manifest.csv --weights yolov8s.pt --out eval_report.json

manifest.csv columns:  video,label,camera,config      (label = accident | normal;
camera and config are optional and fall back to --camera / --config)

A video counts as "flagged" when the pipeline emits at least one event of a type listed in
--types. Results are saved per video under --work, so a Colab disconnect can be resumed
(finished videos are skipped unless --force).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
DEFAULT_TYPES = "stalled_vehicle,abnormal_stop,wrong_way,collision_suspected"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion. Wide for small n, which is the honest picture."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - m) / d, 3), round((c + m) / d, 3))


def collect(args) -> list[dict]:
    jobs: list[dict] = []
    if args.manifest:
        with open(args.manifest, newline="") as f:
            for row in csv.DictReader(f):
                label = row["label"].strip().lower()
                if label not in ("accident", "normal"):
                    sys.exit(f"manifest label must be accident or normal, got {label!r}")
                jobs.append({"video": row["video"].strip(), "label": label,
                             "camera": (row.get("camera") or args.camera).strip(),
                             "config": (row.get("config") or args.config).strip()})
    else:
        for label, folder in (("accident", args.accident), ("normal", args.normal)):
            if not folder:
                continue
            for p in sorted(Path(folder).rglob("*")):
                if p.suffix.lower() in VIDEO_EXT:
                    jobs.append({"video": str(p), "label": label, "camera": args.camera, "config": args.config})
    if not jobs:
        sys.exit("No videos found. Pass --accident/--normal folders or a --manifest.")
    for j in jobs:
        if not j["config"]:
            sys.exit("A config is required (--config, or a config column in the manifest).")
    return jobs


def run_pipeline(job: dict, out_dir: Path, args) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "rahi.pipeline", "--video", job["video"], "--camera", job["camera"],
           "--config", job["config"], "--weights", args.weights, "--out", str(out_dir)]
    if args.imgsz:
        cmd += ["--imgsz", str(args.imgsz)]
    if args.device:
        cmd += ["--device", args.device]
    cmd += args.extra.split() if args.extra else []
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return False, " | ".join(tail)
    return True, ""


def read_types(out_dir: Path) -> list[str]:
    p = out_dir / "events.jsonl"
    if not p.exists():
        return []
    return [json.loads(l).get("type", "") for l in p.read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accident", help="folder of videos that contain an accident")
    ap.add_argument("--normal", help="folder of normal-traffic videos")
    ap.add_argument("--manifest", help="CSV with video,label[,camera,config]")
    ap.add_argument("--config", default="", help="rahi YAML config (lanes + thresholds)")
    ap.add_argument("--camera", default="cam_demo")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--extra", default="", help="extra flags passed to rahi.pipeline, as one string")
    ap.add_argument("--types", default=DEFAULT_TYPES, help="comma list of event types that count as a flag")
    ap.add_argument("--work", default="runs/eval", help="per-video pipeline outputs go here")
    ap.add_argument("--out", default="data/replay/eval_report.json")
    ap.add_argument("--force", action="store_true", help="re-run videos that already have results")
    args = ap.parse_args()

    flag_types = {t.strip() for t in args.types.split(",") if t.strip()}
    jobs = collect(args)
    work = Path(args.work)
    per_video, errors = [], []

    for i, job in enumerate(jobs, 1):
        stem = Path(job["video"]).stem
        out_dir = work / f"{job['label']}_{i:03d}_{stem}"
        done = (out_dir / "events.jsonl").exists() or (out_dir / "_ok").exists()
        if args.force or not done:
            out_dir.mkdir(parents=True, exist_ok=True)
            ok, err = run_pipeline(job, out_dir, args)
            if not ok:
                errors.append({"video": job["video"], "error": err})
                print(f"[{i}/{len(jobs)}] ERROR {job['video']}: {err}")
                continue
            (out_dir / "_ok").write_text("ok")
        types = read_types(out_dir)
        hit = [t for t in types if t in flag_types]
        per_video.append({"video": Path(job["video"]).name, "label": job["label"], "camera": job["camera"],
                          "flagged": bool(hit), "events": len(types), "types": ", ".join(sorted(set(hit)))})
        print(f"[{i}/{len(jobs)}] {job['label']:8s} {Path(job['video']).name}: {len(hit)} flagged events")

    acc = [v for v in per_video if v["label"] == "accident"]
    nor = [v for v in per_video if v["label"] == "normal"]
    a_hit, n_hit = sum(v["flagged"] for v in acc), sum(v["flagged"] for v in nor)

    def rate(k, n):
        lo, hi = wilson(k, n)
        return {"videos": n, "flagged": k, "rate": round(k / n, 3) if n else None, "ci95_low": lo, "ci95_high": hi}

    by_type = Counter()
    for v in per_video:
        for t in filter(None, v["types"].split(", ")):
            by_type[(t, v["label"])] += 1
    by_type_table = {t: {"accident_videos": by_type[(t, "accident")], "normal_videos": by_type[(t, "normal")]}
                     for t in sorted({t for t, _ in by_type})}

    report = {
        "video_level": {"accident_videos": len(acc), "accident_flagged": a_hit,
                        "normal_videos": len(nor), "normal_flagged": n_hit, "per_video": per_video},
        "overall": {"accident (recall)": rate(a_hit, len(acc)), "normal (false alarm rate)": rate(n_hit, len(nor))},
        "by_event_type": by_type_table,
        # plain string on purpose: app.py draws every dict-valued key as a table, so keep this one a string
        "notes": f"flag types: {', '.join(sorted(flag_types))}; config: {args.config or 'per-video (manifest)'}; "
                 f"weights: {args.weights}; failed videos: {len(errors)}",
    }
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(report, indent=2))
    print(f"\nAccident videos flagged: {a_hit}/{len(acc)}   Normal videos with false alarms: {n_hit}/{len(nor)}")
    if errors:
        print(f"{len(errors)} videos failed (see messages above); they are not counted.")
    print(f"Wrote {outp}")


if __name__ == "__main__":
    main()
