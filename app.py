"""Rahi operator control room, replay mode.

Reads events.jsonl (+ evidence clips) written by rahi.pipeline and replays them on a clock.
Uses data/replay/ when present, otherwise the synthetic data/demo/ set.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data"
BASE = DATA / "replay" if (DATA / "replay" / "events.jsonl").exists() else DATA / "demo"
st.set_page_config(page_title="Rahi · Control room", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem}
.stButton>button{border-radius:14px;min-height:44px;width:100%}
.pill{display:inline-block;padding:2px 10px;border-radius:9px;font-size:12px;font-weight:600;color:#0B0E0F}
.card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:16px;padding:14px;margin-bottom:10px}
</style>""", unsafe_allow_html=True)

LABEL = {"stalled_vehicle": "Stalled vehicle", "abnormal_stop": "Abnormal stop", "wrong_way": "Wrong-way driving",
         "collision_suspected": "Collision suspected", "emergency_vehicle": "Emergency vehicle"}
SEV_COLOR = {"critical": "#F6C945", "high": "#F6C945", "medium": "#F2F5F4", "info": "#8CE99A"}
SEV_TEXT = {"critical": "Critical", "high": "High", "medium": "To verify", "info": "Green corridor"}
SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "info": 3}
UNITS = [("Tow unit T-04", "3 min"), ("Patrol P-12", "5 min")]
FALLBACK_CAM = {"name": "Unknown camera", "lat": 28.6139, "lon": 77.2090}  # only used to centre an empty map


@st.cache_data
def load():
    base = BASE
    rows = [json.loads(l) for l in (base / "events.jsonl").read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    df["id"] = df.index
    for col, default in (("lane", ""), ("details", None), ("clip", None), ("severity", "medium"), ("confidence", 0.5)):
        if col not in df:
            df[col] = default
    df["clip_path"] = df["clip"].map(lambda c: str(base / "clips" / Path(c).name)
                                     if isinstance(c, str) and (base / "clips" / Path(c).name).exists() else None)
    cams = {k: v for k, v in json.loads((DATA / "cameras.json").read_text()).items() if not k.startswith("_")}
    return df, cams, base.name == "demo"


df, cams, is_demo = load()
T = float(max(df.t.max() + 15, 60))
ss = st.session_state
for k, v in (("clock", 0.0), ("playing", False), ("selected", None), ("decisions", {}), ("published", []), ("log", [])):
    ss.setdefault(k, v)


def cam_of(name):
    return cams.get(name, {**FALLBACK_CAM, "name": name})  # no pin is drawn for cameras missing from cameras.json


def why(e):
    d = e.details if isinstance(e.details, dict) else {}
    if e.type in ("stalled_vehicle", "abnormal_stop"):
        return f"Stationary {d.get('stopped_s', 0):.0f} s in lane {e.lane} while {d.get('peers', 0)} other vehicles were in the lane"
    if e.type == "wrong_way":
        return f"Moving against the legal direction of lane {e.lane} (alignment {d.get('cos', '–')})"
    if e.type == "emergency_vehicle":
        return f"{d.get('vehicle', 'Emergency vehicle')} approaching: lane held green"
    return "Flagged by the detection model"


def record(entry):
    entry = {**entry, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "demo" if is_demo else "replay"}
    ss.log.append(entry)
    try:
        with open(DATA / "feedback.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def decide(i, decision, e):
    ss.decisions[i] = {"decision": decision}
    record({"event_id": i, "decision": decision, "type": e["type"], "camera": e["camera"],
            "t": float(e["t"]), "confidence": float(e["confidence"])})


def advise(kind, e):
    cam = cam_of(e["camera"])
    if kind == "publish":
        ss.published.append({"text": f"{LABEL.get(e['type'], e['type'])} near {cam['name']}. Expect delays and consider an alternate route.",
                             "severity": e["severity"], "t": float(ss.clock)})
        ss.toast = "Published to the public feed"
    else:
        ss.toast = "Advisory sent to the signal operator (advisory only)"
    record({"event_id": int(e["id"]), "action": kind, "camera": e["camera"]})


def assign(name, p):
    record({"event_id": p["id"], "action": "assign", "unit": name})
    ss.toast = f"{name} assigned"


def set_clock():
    ss.clock = float(ss.scrub)


def toggle():
    ss.playing = not ss.playing


def reset():
    ss.clock, ss.playing, ss.selected = 0.0, False, None
    ss.pop("scrub", None)

with st.sidebar:
    st.markdown("## Rahi")
    st.caption("Road accidents and hazards identification")
    view = st.radio("View", ["Control room", "Model performance", "Public feed", "Decision log"], key="view")
    st.divider()
    c1, c2 = st.columns(2)
    c1.button("Pause" if ss.playing else "Play", on_click=toggle)
    c2.button("Reset", on_click=reset)
    st.select_slider("Replay speed (×)", options=[1, 2, 5, 10], value=5, key="speed")
    if not ss.playing:
        st.slider("Replay time (s)", 0, int(T), int(ss.clock), key="scrub", on_change=set_clock)
    st.caption("Data: synthetic demo set" if is_demo else "Data: replayed from recorded footage")
    missing = sorted(set(df.camera) - set(cams))
    if missing:
        st.caption(f"No map location for: {', '.join(missing)}. Add them to data/cameras.json.")


def hex_rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def status(i):
    return ss.decisions.get(int(i), {}).get("decision", "open")


def draw_map(arrived):
    import pydeck as pdk
    cam_df = pd.DataFrame([{"lat": c["lat"], "lon": c["lon"]} for c in cams.values()])
    ev = []
    for _, e in arrived.iterrows():
        if e.camera not in cams:
            continue
        c, s = cam_of(e.camera), status(e.id)
        color = [140, 150, 148] if s == "false_alert" else [46, 230, 197] if s == "confirmed" else hex_rgb(SEV_COLOR[e.severity])
        ev.append({"lat": c["lat"], "lon": c["lon"], "color": color, "r": 700 if ss.selected == int(e.id) else 420,
                   "tip": f"{LABEL.get(e.type, e.type)} · {c['name']}"})
    layers = [pdk.Layer("ScatterplotLayer", cam_df, get_position="[lon, lat]", get_radius=160, get_fill_color=[46, 230, 197, 90])]
    if ev:
        layers.append(pdk.Layer("ScatterplotLayer", pd.DataFrame(ev), get_position="[lon, lat]", get_radius="r",
                                get_fill_color="color", pickable=True))
    view_state = pdk.ViewState(latitude=float(cam_df.lat.mean()), longitude=float(cam_df.lon.mean()), zoom=9.6)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view_state, map_provider="carto",
                             map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
                             tooltip={"text": "{tip}"}))


if view == "Control room":
    @st.fragment(run_every=1.0 if ss.playing else None)
    def live():
        msg = ss.pop("toast", None)
        if msg:
            st.toast(msg)
        if ss.playing:
            ss.clock = min(T, ss.clock + float(ss.speed))
            if ss.clock >= T:
                ss.playing = False
                st.rerun()
        arrived = df[df.t <= ss.clock]
        n_conf = sum(status(i) == "confirmed" for i in arrived.id)
        n_false = sum(status(i) == "false_alert" for i in arrived.id)
        n_open = sum(status(i) == "open" and s != "info" for i, s in zip(arrived.id, arrived.severity))
        m, s = divmod(int(ss.clock), 60)
        st.progress(min(ss.clock / T, 1.0), text=f"Replay {m:02d}:{s:02d}" + ("  ·  demo data" if is_demo else ""))
        left, mid, right = st.columns([1.3, 1.7, 1.4], gap="medium")

        with left:
            st.subheader("Incident queue")
            f = st.radio("Filter", ["All", "Critical", "To verify"], horizontal=True, key="filter", label_visibility="collapsed")
            q = arrived[pd.Series([status(i) == "open" for i in arrived.id], index=arrived.index, dtype=bool)]
            if f == "Critical":
                q = q[q.severity.isin(["critical", "high"])]
            elif f == "To verify":
                q = q[q.severity == "medium"]
            q = q.assign(rank=q.severity.map(SEV_ORDER)).sort_values(["rank", "t"], ascending=[True, False]).head(8)
            if q.empty:
                st.info("No open incidents yet. Press Play." if arrived.empty else "Queue is clear.")
            for _, e in q.iterrows():
                with st.container(border=True):
                    a, b = st.columns([3, 1])
                    mm, ss_ = divmod(int(e.t), 60)
                    a.markdown(f"**{LABEL.get(e.type, e.type)}**  \n<span class='pill' style='background:{SEV_COLOR[e.severity]}'>"
                               f"{SEV_TEXT[e.severity]}</span> <small>{cam_of(e.camera)['name']} · {e.confidence:.0%} · {mm:02d}:{ss_:02d}</small>",
                               unsafe_allow_html=True)
                    if b.button("Review", key=f"ev{e.id}", type="primary" if ss.selected == int(e.id) else "secondary"):
                        ss.selected = int(e.id)

        with mid:
            k = st.columns(4)
            k[0].metric("Cameras reporting", int(arrived.camera.nunique()))
            k[1].metric("Open incidents", n_open)
            k[2].metric("Confirmed / false", f"{n_conf} / {n_false}")
            k[3].metric("Operator precision", f"{n_conf / (n_conf + n_false):.0%}" if n_conf + n_false else "–",
                        help="Confirmed ÷ (confirmed + false alerts), from operator decisions")
            try:
                draw_map(arrived)
            except Exception:
                pts = [{"lat": cam_of(c)["lat"], "lon": cam_of(c)["lon"]} for c in arrived.camera if c in cams] or [FALLBACK_CAM]
                st.map(pd.DataFrame(pts))

        with right:
            sel = ss.selected
            row = df[(df.id == sel) & (df.t <= ss.clock)] if sel is not None else df.iloc[0:0]
            if row.empty:
                st.subheader("Verify")
                st.info("Select an incident from the queue.")
                return
            e = row.iloc[0]
            cam = cam_of(e.camera)
            st.subheader(f"Verify · {LABEL.get(e.type, e.type)}")
            st.markdown(f"<span class='pill' style='background:{SEV_COLOR[e.severity]}'>{SEV_TEXT[e.severity]}</span> "
                        f"&nbsp;{cam['name']} · lane {e.lane}", unsafe_allow_html=True)
            if e.clip_path:
                st.video(e.clip_path, autoplay=True, muted=True, loop=True)
            else:
                st.markdown("<div class='card'>No evidence clip for this event.</div>", unsafe_allow_html=True)
            st.caption("Why flagged")
            st.write(why(e))
            st.progress(float(e.confidence), text=f"Confidence {e.confidence:.0%}")
            st.caption("Confidence is heuristic until calibrated on held-out data.")
            payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in e.to_dict().items() if k in ("id", "type", "camera", "t", "confidence", "severity")}
            if status(e.id) == "open":
                a, b = st.columns(2)
                a.button("Confirm & dispatch", type="primary", on_click=decide, args=(int(e.id), "confirmed", payload))
                b.button("False alert", on_click=decide, args=(int(e.id), "false_alert", payload))
            else:
                st.success("Confirmed" if status(e.id) == "confirmed" else "Marked as false alert")
            if status(e.id) == "confirmed":
                st.markdown("**Nearest response units**")
                for name, eta in UNITS:
                    u1, u2 = st.columns([2, 1])
                    u1.write(f"{name} · {eta}")
                    u2.button("Assign", key=f"u{e.id}{name}", on_click=assign, args=(name, payload))
                st.markdown("**Advisory actions** (advisory only)")
                st.button("Send junction advisory to signal operator", key=f"sig{e.id}", on_click=advise, args=("signal_advisory", payload))
                st.button("Publish reroute to public feed", key=f"pub{e.id}", on_click=advise, args=("publish", payload))

    live()

elif view == "Model performance":
    st.subheader("Model performance")
    rp = BASE / "eval_report.json"
    if not rp.exists():
        st.info("No evaluation loaded yet. Run eval/evaluate.py with --out eval_report.json on labelled videos and put the file in data/replay/.")
    else:
        rep = json.loads(rp.read_text())
        st.caption("Computed offline by eval/evaluate.py. Small test sets have wide error bars, so read this as a pilot result.")
        vl = rep.get("video_level")
        if vl:
            a, b = st.columns(2)
            a.metric("Accident videos flagged", f"{vl['accident_flagged']} / {vl['accident_videos']}")
            b.metric("Normal videos with false alarms", f"{vl['normal_flagged']} / {vl['normal_videos']}")
            st.dataframe(pd.DataFrame(vl["per_video"]), hide_index=True)
        for key, res in rep.items():
            if key == "video_level" or not isinstance(res, dict):
                continue
            with st.expander(key, expanded=(key == "overall")):
                st.dataframe(pd.DataFrame(res).T)

elif view == "Public feed":
    st.subheader("Public incident feed")
    st.caption("What drivers would see: confirmed incidents published by the control room.")
    if is_demo:
        st.info("Demo data")
    if not ss.published:
        st.info("Nothing published yet. Confirm an incident in the control room, then publish it.")
    for p in reversed(ss.published):
        m, s = divmod(int(p["t"]), 60)
        st.markdown(f"<div class='card'><span class='pill' style='background:{SEV_COLOR.get(p['severity'], '#F6C945')}'>"
                    f"Live</span> &nbsp;{p['text']}<br><small>Published at replay {m:02d}:{s:02d}</small></div>", unsafe_allow_html=True)

else:
    st.subheader("Decision log")
    st.caption("Every operator decision. Confirmed vs false alerts give a real precision figure and labelled data for retraining.")
    if ss.log:
        log = pd.DataFrame(ss.log)
        st.dataframe(log, hide_index=True)
        st.download_button("Download feedback.jsonl", "\n".join(json.dumps(r) for r in ss.log), "feedback.jsonl")
    else:
        st.info("No decisions yet.")
