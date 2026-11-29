"""Build the data/ folder that app.py (Rahi control room) reads.

Two modes
---------
1) Real events, from one or more rahi.pipeline runs:

    python prepare_replay.py --run runs/real1 \
        --loc "cam_demo=28.6280,77.2410,Test camera"

   Each --run folder must contain events.jsonl (and, if the pipeline saved them,
   the evidence clips it names in the "clip" field). Output goes to data/replay/.
   app.py prefers data/replay/ and falls back to data/demo/.

2) A clearly synthetic demo set, so the app always starts:

    python prepare_replay.py --demo

   Output goes to data/demo/. The app labels it "synthetic demo set".

Several --run folders are interleaved on one replay clock. Use --stagger to start
each run N seconds after the previous one so they do not all fire at t=0.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

REQUIRED = ("t", "camera", "type")
DEFAULTS = {"confidence": 0.5, "severity": "medium", "lane": "", "details": None, "clip": None}
VALID_SEVERITY = {"critical", "high", "medium", "info"}

DEMO_CAMERAS = {
    "cam_01": ("Ghazipur Flyover", 28.6247, 77.3236),
    "cam_02": ("DND Flyway", 28.5770, 77.2830),
    "cam_03": ("Ashram Chowk", 28.5710, 77.2610),
    "cam_04": ("ITO Junction", 28.6290, 77.2410),
    "cam_05": ("Kalindi Kunj Road", 28.5320, 77.3040),
    "cam_06": ("Noida Sector 62 Link", 28.6270, 77.3660),
    "cam_07": ("Anand Vihar Crossing", 28.6470, 77.3160),
}


def read_events(path: Path) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            sys.exit(f"{path}: line {n} is not valid JSON ({e})")
    return rows


def find_clip(run: Path, clip_field) -> Path | None:
    """The pipeline stores a path; it may be relative to another working dir, so try a few places."""
    if not isinstance(clip_field, str) or not clip_field:
        return None
    name = Path(clip_field).name
    for cand in (Path(clip_field), run / clip_field, run / "clips" / name, run / name):
        if cand.is_file():
            return cand
    hits = list(run.rglob(name))
    return hits[0] if hits else None


def write_cameras(data_dir: Path, locs: dict[str, tuple[str, float, float]], force: bool) -> None:
    path = data_dir / "cameras.json"
    cams = json.loads(path.read_text()) if path.exists() else {}
    for key, (name, lat, lon) in locs.items():
        if key in cams and not force:
            continue
        cams[key] = {"name": name, "lat": lat, "lon": lon}
    cams.setdefault("_note", "Camera locations. Keys starting with _ are ignored by the app.")
    path.write_text(json.dumps(cams, indent=2, ensure_ascii=False))


def parse_loc(text: str) -> tuple[str, tuple[str, float, float]]:
    # "cam_demo=28.628,77.241,Display name"
    try:
        key, rest = text.split("=", 1)
        lat, lon, name = rest.split(",", 2)
        return key.strip(), (name.strip(), float(lat), float(lon))
    except ValueError:
        sys.exit(f'--loc must look like "cam_demo=28.628,77.241,Camera name" (got: {text!r})')


def build_real(args) -> None:
    data_dir = Path(args.data)
    out = data_dir / "replay"
    if out.exists() and args.clean:
        shutil.rmtree(out)
    (out / "clips").mkdir(parents=True, exist_ok=True)

    locs = dict(parse_loc(t) for t in args.loc)
    all_rows: list[dict] = []
    copied = missing_clips = 0
    for idx, run_s in enumerate(args.run):
        run = Path(run_s)
        ev_path = run / "events.jsonl"
        if not ev_path.exists():
            sys.exit(f"{ev_path} not found. Run rahi.pipeline first and pass its --out folder.")
        rows = read_events(ev_path)
        offset = idx * args.stagger
        for r in rows:
            for k in REQUIRED:
                if k not in r:
                    sys.exit(f"{ev_path}: an event is missing the required field '{k}': {r}")
            for k, v in DEFAULTS.items():
                r.setdefault(k, v)
            if r["severity"] not in VALID_SEVERITY:
                r["severity"] = "medium"
            r["t"] = round(float(r["t"]) + offset, 2)
            r["confidence"] = round(float(r["confidence"]), 3)
            src = find_clip(run, r.get("clip"))
            if src is not None:
                new_name = f"r{idx}_{src.name}"
                shutil.copy2(src, out / "clips" / new_name)
                r["clip"] = new_name
                copied += 1
            else:
                if r.get("clip"):
                    missing_clips += 1
                r["clip"] = None
            r.pop("box", None)  # not used by the app; keeps the file small
            all_rows.append(r)
        print(f"{run}: {len(rows)} events")

    all_rows.sort(key=lambda r: r["t"])
    (out / "events.jsonl").write_text("\n".join(json.dumps(r) for r in all_rows) + "\n")

    cams_in_events = sorted({r["camera"] for r in all_rows})
    write_cameras(data_dir, locs, args.force)
    known = json.loads((data_dir / "cameras.json").read_text())
    unplaced = [c for c in cams_in_events if c not in known]
    print(f"\nWrote {out / 'events.jsonl'}: {len(all_rows)} events, {copied} evidence clips copied")
    if missing_clips:
        print(f"WARNING: {missing_clips} events name a clip file that was not found; they will show 'no evidence clip'.")
    if unplaced:
        print("WARNING: no map location for: " + ", ".join(unplaced))
        for c in unplaced:
            print(f'   add:  --loc "{c}=LAT,LON,Display name"')
    print("Next: commit the whole data/ folder to GitHub, then reboot the Streamlit app.")


def build_demo(args) -> None:
    data_dir = Path(args.data)
    out = data_dir / "demo"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    kinds = [("stalled_vehicle", "high"), ("abnormal_stop", "medium"), ("wrong_way", "critical"),
             ("collision_suspected", "critical"), ("emergency_vehicle", "info")]
    rows = []
    for i in range(24):
        kind, sev = rng.choice(kinds)
        cam = rng.choice(sorted(DEMO_CAMERAS))
        lane = rng.choice(["LEFT", "MID", "RIGHT"])
        rows.append({
            "video": f"demo_{i:02d}.mp4", "camera": cam, "type": kind,
            "t": round(rng.uniform(5, 170), 2), "confidence": round(rng.uniform(0.45, 0.95), 3),
            "severity": sev, "lane": lane, "clip": None,
            "details": {"stopped_s": float(rng.choice([6, 9, 14, 22])), "peers": rng.randint(2, 20), "cls": "car",
                        "cos": round(rng.uniform(-0.99, -0.6), 2)},
        })
    rows.sort(key=lambda r: r["t"])
    (out / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    write_cameras(data_dir, {k: v for k, v in DEMO_CAMERAS.items()}, args.force)
    print(f"Wrote synthetic demo set: {out / 'events.jsonl'} ({len(rows)} events, SYNTHETIC)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="rahi.pipeline --out folder (repeatable)")
    ap.add_argument("--loc", action="append", default=[], help='"camera_key=lat,lon,Display name" (repeatable)')
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between the start of consecutive runs")
    ap.add_argument("--data", default="data", help="data folder read by app.py")
    ap.add_argument("--clean", action="store_true", help="delete data/replay before writing")
    ap.add_argument("--force", action="store_true", help="overwrite existing camera locations")
    ap.add_argument("--demo", action="store_true", help="write the synthetic demo set instead")
    args = ap.parse_args()
    if args.demo:
        build_demo(args)
    elif args.run:
        build_real(args)
    else:
        ap.error("give at least one --run folder, or --demo")


if __name__ == "__main__":
    main()
