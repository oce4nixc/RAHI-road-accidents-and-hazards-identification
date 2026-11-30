"""Build the data/ folder that app.py (Rahi control room) reads.

1) Real events from rahi.pipeline runs (written to data/replay/):

    python prepare_replay.py --run runs/real1 \
        --loc "highway_stress=28.6280,77.2410,Test clip (stock footage)"

2) Add SIMULATED events to an existing data/replay/ so the dashboard has more to show.
   They are tagged origin="simulated" and the app labels them SIM. Re-running replaces
   the previous simulated events and never touches the recorded ones:

    python prepare_replay.py --add-sim 45 --data data

3) A fully synthetic demo set (written to data/demo/, used when data/replay/ is absent):

    python prepare_replay.py --demo --n 48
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


def write_events(path: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: r["t"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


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
    path.parent.mkdir(parents=True, exist_ok=True)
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


# ---------------------------------------------------------------- simulated events
def make_sim_events(n: int, cams: list[str], t_start: float, t_end: float, rng: random.Random) -> list[dict]:
    """Plausible incident 'stories' (a stop that escalates to a stall, wrong-way, collision, emergency).
    Everything here is invented and tagged origin='simulated'."""
    if not cams:
        sys.exit("No cameras to attach simulated events to.")
    t_end = max(t_end, t_start + 60)
    out: list[dict] = []
    tid = 100

    def add(kind, cam, lane, t, conf, sev, details, track):
        out.append({"video": f"sim_{cam}.mp4", "camera": cam, "type": kind, "t": round(t, 2),
                    "frame": int(t * 25), "confidence": round(conf, 3), "severity": sev, "lane": lane,
                    "track_id": track, "clip": None, "details": details, "origin": "simulated"})

    while len(out) < n:
        cam, lane = rng.choice(cams), rng.choice(["LEFT", "MID", "RIGHT"])
        t = rng.uniform(t_start, t_end - 40)
        tid += 1
        r = rng.random()
        if r < 0.35:  # a stop that may escalate to a stall
            d = {"stopped_s": round(rng.uniform(6, 12), 1), "peers": rng.randint(3, 22), "cls": rng.choice(["car", "car", "truck", "bus"])}
            add("abnormal_stop", cam, lane, t, rng.uniform(0.45, 0.85), "medium", d, tid)
            if rng.random() < 0.8:
                d2 = {**d, "stopped_s": round(rng.uniform(20, 28), 1)}
                add("stalled_vehicle", cam, lane, t + rng.uniform(10, 25), rng.uniform(0.5, 0.9), "high", d2, tid)
        elif r < 0.55:
            add("wrong_way", cam, lane, t, rng.uniform(0.55, 0.95), "critical", {"cos": round(rng.uniform(-0.99, -0.6), 2), "cls": "car"}, tid)
        elif r < 0.70:
            add("collision_suspected", cam, lane, t, rng.uniform(0.5, 0.9), "critical", {"peers": rng.randint(2, 15), "cls": "car"}, tid)
        else:
            add("emergency_vehicle", cam, lane, t, rng.uniform(0.6, 0.95), "info",
                {"vehicle": rng.choice(["Ambulance", "Fire tender", "Police vehicle"])}, tid)
    return sorted(out, key=lambda r: r["t"])[:n]


# ---------------------------------------------------------------- modes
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
            r["origin"] = "recorded"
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

    write_events(out / "events.jsonl", all_rows)
    write_cameras(data_dir, locs, args.force)
    known = json.loads((data_dir / "cameras.json").read_text())
    unplaced = sorted({r["camera"] for r in all_rows} - set(known))
    print(f"\nWrote {out / 'events.jsonl'}: {len(all_rows)} events, {copied} evidence clips copied")
    if missing_clips:
        print(f"WARNING: {missing_clips} events name a clip file that was not found; they will show 'no evidence clip'.")
    for c in unplaced:
        print(f'WARNING: no map location for {c}. Add:  --loc "{c}=LAT,LON,Display name"')
    if args.add_sim:
        add_sim(args)
    else:
        print("Next: commit the whole data/ folder to GitHub.")


def add_sim(args) -> None:
    data_dir = Path(args.data)
    evp = data_dir / "replay" / "events.jsonl"
    if not evp.exists():
        sys.exit(f"{evp} not found. Build the recorded events first with --run.")
    rows = [r for r in read_events(evp) if r.get("origin", "recorded") != "simulated"]
    for r in rows:
        r.setdefault("origin", "recorded")
    write_cameras(data_dir, DEMO_CAMERAS, False)
    real_cams = {r["camera"] for r in rows}
    cams = [k for k in DEMO_CAMERAS if k not in real_cams]
    t_end = max([170.0] + [r["t"] + 100 for r in rows])
    sim = make_sim_events(args.add_sim, cams, 10.0, t_end, random.Random(args.seed))
    write_events(evp, rows + sim)
    print(f"Kept {len(rows)} recorded events, added {len(sim)} SIMULATED events on {len(cams)} cameras -> {evp}")
    print("Next: commit the whole data/ folder to GitHub.")


def build_demo(args) -> None:
    data_dir = Path(args.data)
    write_cameras(data_dir, DEMO_CAMERAS, args.force)
    sim = make_sim_events(args.n, list(DEMO_CAMERAS), 5.0, 175.0, random.Random(args.seed))
    write_events(data_dir / "demo" / "events.jsonl", sim)
    print(f"Wrote synthetic demo set: {data_dir / 'demo' / 'events.jsonl'} ({len(sim)} events, SIMULATED)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="rahi.pipeline --out folder (repeatable)")
    ap.add_argument("--loc", action="append", default=[], help='"camera_key=lat,lon,Display name" (repeatable)')
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between the start of consecutive runs")
    ap.add_argument("--data", default="data", help="data folder read by app.py")
    ap.add_argument("--clean", action="store_true", help="delete data/replay before writing")
    ap.add_argument("--force", action="store_true", help="overwrite existing camera locations")
    ap.add_argument("--add-sim", type=int, default=0, metavar="N", help="add N simulated events to data/replay")
    ap.add_argument("--demo", action="store_true", help="write the synthetic demo set instead")
    ap.add_argument("--n", type=int, default=48, help="events in the --demo set")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.demo:
        build_demo(args)
    elif args.run:
        build_real(args)
    elif args.add_sim:
        add_sim(args)
    else:
        ap.error("give --run, --add-sim N, or --demo")


if __name__ == "__main__":
    main()
