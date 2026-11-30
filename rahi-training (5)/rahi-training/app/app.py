"""Rahi operator control room, replay mode.

Reads events.jsonl (+ evidence clips) written by rahi.pipeline and replays them on a clock.
Uses data/replay/ when present, otherwise the synthetic data/demo/ set.
Events tagged origin="simulated" are shown with a SIM label; everything else is recorded footage.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data"
APP_VERSION = "v5 · footage + samples"
try:
    from logo_data import ICON_B64, LOGO_B64  # logo is embedded in the code, no static files needed
except Exception:
    LOGO_B64 = ICON_B64 = None
BASE = DATA / "replay" if (DATA / "replay" / "events.jsonl").exists() else DATA / "demo"
page_icon = None
if ICON_B64:
    import base64
    import io

    from PIL import Image
    page_icon = Image.open(io.BytesIO(base64.b64decode(ICON_B64)))
st.set_page_config(page_title="Rahi · Control room", layout="wide", page_icon=page_icon)

# Palette taken from the Rahi logo: dark brown, cream, olive, mustard sun, burnt orange road
BROWN, SURFACE, CREAM = "#1F1712", "#2B2018", "#F3EBD8"
OLIVE, OLIVE_L, MUSTARD, ORANGE, SAND, GREY = "#5F6B2E", "#A3B352", "#E0A030", "#E8683B", "#E8D9A8", "#9A8F82"

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@500;700;800&display=swap');
html, body, .stApp, [data-testid="stSidebar"], .stMarkdown, .stButton button, label, h1, h2, h3, h4 {{font-family:'Nunito',sans-serif !important}}
.stApp{{background:{BROWN};color:{CREAM}}}
[data-testid="stSidebar"]{{background:{SURFACE}}}
[data-testid="stHeader"]{{background:transparent}}
.block-container{{padding-top:1.1rem}}
.stButton>button{{border-radius:14px;min-height:44px;width:100%;font-weight:700}}
[data-testid="stBaseButton-primary"]{{background:{OLIVE};border-color:{OLIVE};color:{CREAM}}}
[data-testid="stBaseButton-primary"]:hover{{background:#6E7B35;border-color:#6E7B35;color:#fff}}
[class*="st-key-fa_"] button{{border:1px solid {ORANGE};color:#F2A184}}
[class*="st-key-fa_"] button:hover{{background:{ORANGE};border-color:{ORANGE};color:{BROWN}}}
.pill{{display:inline-block;padding:2px 10px;border-radius:9px;font-size:12px;font-weight:700;color:{BROWN}}}
.card{{background:rgba(243,235,216,.05);border:1px solid rgba(243,235,216,.12);border-radius:16px;padding:14px;margin-bottom:10px}}
.kpi{{border-radius:14px;padding:10px 14px;background:rgba(243,235,216,.05);border:1px solid rgba(243,235,216,.1);border-left:5px solid var(--c)}}
.kpi .l{{font-size:12px;opacity:.75}}
.kpi .v{{font-size:28px;font-weight:800;line-height:1.15;color:var(--c)}}
.legend{{font-size:12px;opacity:.9;margin:2px 0 10px}}
.dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}}
.tag{{display:inline-block;padding:1px 8px;border-radius:8px;font-size:11px;font-weight:700;margin-left:6px}}
.tag-sim{{background:rgba(224,160,48,.16);color:{MUSTARD};border:1px solid {MUSTARD}}}
.tag-rec{{background:rgba(163,179,82,.16);color:{OLIVE_L};border:1px solid {OLIVE_L}}}
.sub{{opacity:.7;font-size:12px;line-height:1.3;margin-bottom:6px}}
[data-testid="stSidebarHeader"]{{min-height:2.2rem;padding-top:.4rem;padding-bottom:0}}
[data-testid="stSidebarUserContent"]{{padding-top:0}}
</style>""", unsafe_allow_html=True)

GREEN, AMBER, YELLOW, RED = OLIVE_L, MUSTARD, SAND, ORANGE
LABEL = {"stalled_vehicle": "Stalled vehicle", "abnormal_stop": "Abnormal stop", "wrong_way": "Wrong-way driving",
         "collision_suspected": "Collision suspected", "emergency_vehicle": "Emergency vehicle"}
SEV_COLOR = {"critical": RED, "high": AMBER, "medium": YELLOW, "info": GREEN}
SEV_TEXT = {"critical": "Critical", "high": "High", "medium": "To verify", "info": "Green corridor"}
SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "info": 3}
VIEWS = ["Control room", "Footage", "Detector samples", "Model performance", "Public feed", "Decision log"]
UNITS = [("Tow unit T-04", "3 min"), ("Patrol P-12", "5 min")]
FALLBACK_CAM = {"name": "Unknown camera", "lat": 28.6139, "lon": 77.2090}  # only used to centre an empty map


@st.cache_data
def load():
    base = BASE
    rows = [json.loads(l) for l in (base / "events.jsonl").read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    df["id"] = df.index
    origin_default = "simulated" if base.name == "demo" else "recorded"
    for col, default in (("lane", ""), ("details", None), ("clip", None), ("severity", "medium"),
                         ("confidence", 0.5), ("origin", origin_default)):
        if col not in df:
            df[col] = default
    df["severity"] = df["severity"].where(df["severity"].isin(SEV_COLOR), "medium")
    df["clip_path"] = df["clip"].map(lambda c: str(base / "clips" / Path(c).name)
                                     if isinstance(c, str) and (base / "clips" / Path(c).name).exists() else None)
    if "frame_img" not in df:
        df["frame_img"] = None
    df["frame_path"] = df["frame_img"].map(lambda c: str(base / "frames" / Path(c).name)
                                           if isinstance(c, str) and (base / "frames" / Path(c).name).exists() else None)
    cams = json.loads((DATA / "cameras.json").read_text())
    if (base / "cameras.json").exists():  # cameras added by tools/prepare_replay.py
        cams.update(json.loads((base / "cameras.json").read_text()))
    cams = {k: v for k, v in cams.items() if not k.startswith("_")}
    return df, cams, base.name == "demo"


all_df, cams, is_demo = load()
ss = st.session_state
n_sim = int((all_df.origin == "simulated").sum())
has_rec = bool((all_df.origin != "simulated").any())
df = all_df if ss.get("show_sim", not has_rec) else all_df[all_df.origin != "simulated"]
if df.empty:
    df = all_df
T = float(max(df.t.max() + 15, 60))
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
    if e.type == "collision_suspected":
        return f"Abrupt stop with overlapping tracks in lane {e.lane}"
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
        if any(p["id"] == int(e["id"]) for p in ss.published):
            ss.toast = "Already published"
            return
        ss.published.append({"id": int(e["id"]), "type": e["type"], "camera": e["camera"], "lane": e.get("lane", ""),
                             "severity": e["severity"], "t": float(ss.clock)})
        ss.toast = "Published to the public feed"
    else:
        ss.toast = "Advisory sent to the signal operator (advisory only)"
    record({"event_id": int(e["id"]), "action": kind, "camera": e["camera"]})


def retract(i):
    ss.published = [p for p in ss.published if p["id"] != i]
    ss.toast = "Advisory retracted"
    record({"event_id": int(i), "action": "retract"})


ADVICE = {"stalled_vehicle": "A vehicle is stopped in the carriageway. Slow down, expect delays and consider an alternate route.",
          "abnormal_stop": "Traffic is stopping unusually here. Expect delays ahead.",
          "wrong_way": "A wrong-way vehicle has been reported. Drive with extra caution and keep your distance.",
          "collision_suspected": "A possible collision has been reported. Expect closures or delays and consider an alternate route.",
          "emergency_vehicle": "An emergency vehicle is approaching. Move aside and give way."}


def payload_of(e):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in e.to_dict().items()
            if k in ("id", "type", "camera", "t", "confidence", "severity", "lane")}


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


def kpi(col, label, value, color, sub=""):
    col.markdown(f"<div class='kpi' style='--c:{color}'><div class='l'>{label}</div>"
                 f"<div class='v'>{value}</div><div class='l'>{sub or '&nbsp;'}</div></div>", unsafe_allow_html=True)


with st.sidebar:
    if LOGO_B64:
        st.markdown(f"<img src='data:image/png;base64,{LOGO_B64}' alt='Rahi' style='width:100%;max-width:250px;margin:0 0 6px'>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div style='font-size:34px;font-weight:800;letter-spacing:.14em'>RAHI</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub'>Road accidents and hazards identification</div>", unsafe_allow_html=True)
    view = st.radio("View", VIEWS, key="view")
    st.checkbox("Include simulated (SIM) events", value=not has_rec, key="show_sim",
                help="Simulated events are placeholders with no video. Recorded events come from real footage.")
    st.divider()
    st.markdown("**Replay**")
    c1, c2 = st.columns(2)
    c1.button("Pause" if ss.playing else "Play", on_click=toggle, type="primary")
    c2.button("Reset", on_click=reset)
    st.select_slider("Replay speed (×)", options=[1, 2, 5, 10], value=5, key="speed")
    if not ss.playing:
        st.slider("Replay time (s)", 0, int(T), int(ss.clock), key="scrub", on_change=set_clock)
    if is_demo:
        st.caption("Data: synthetic demo set")
    elif n_sim:
        st.caption(f"Data: recorded footage + {n_sim} simulated events (marked SIM)")
    else:
        st.caption(f"Data: replayed from recorded footage · {df.camera.nunique()} cameras / {df.video.nunique() if 'video' in df else '?'} videos")
    st.caption(f"App version: {APP_VERSION}")
    missing = sorted(set(df.camera) - set(cams))
    if missing:
        st.caption(f"No map location for: {', '.join(missing[:6])}{' …' if len(missing) > 6 else ''}. Add them to data/cameras.json.")
    if any(c.get("placeholder") for c in cams.values()):
        st.caption("Some map pins use placeholder locations (dataset clips have no real GPS).")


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
        color = hex_rgb(GREY) if s == "false_alert" else hex_rgb(GREEN) if s == "confirmed" else hex_rgb(SEV_COLOR[e.severity])
        ev.append({"lat": c["lat"], "lon": c["lon"], "color": color, "r": 700 if ss.selected == int(e.id) else 420,
                   "tip": f"{LABEL.get(e.type, e.type)} · {c['name']}" + (" (placeholder location)" if c.get("placeholder") else "")})
    layers = [pdk.Layer("ScatterplotLayer", cam_df, get_position="[lon, lat]", get_radius=160, get_fill_color=hex_rgb(OLIVE_L) + [110])]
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
        st.markdown(f"<div class='legend'><span class='dot' style='background:{RED}'></span>Critical &nbsp; "
                    f"<span class='dot' style='background:{AMBER}'></span>High &nbsp; "
                    f"<span class='dot' style='background:{YELLOW}'></span>To verify &nbsp; "
                    f"<span class='dot' style='background:{GREEN}'></span>Confirmed / clear</div>", unsafe_allow_html=True)
        k = st.columns(4)
        ncam = int(arrived.camera.nunique())
        kpi(k[0], "Cameras reporting", ncam, GREEN if ncam else GREY, f"of {df.camera.nunique()} in this replay")
        kpi(k[1], "Open incidents", n_open, GREEN if n_open == 0 else AMBER if n_open <= 3 else RED, "need an operator")
        kpi(k[2], "Confirmed / false", f"{n_conf} / {n_false}", GREEN if n_conf >= n_false else AMBER, "operator decisions")
        prec = n_conf / (n_conf + n_false) if n_conf + n_false else None
        kpi(k[3], "Operator precision", f"{prec:.0%}" if prec is not None else "–",
            GREY if prec is None else GREEN if prec >= 0.8 else AMBER if prec >= 0.5 else RED, "confirmed ÷ decided")
        left, mid, right = st.columns([1.5, 1.7, 1.4], gap="medium")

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
                    a, b = st.columns([5, 3])
                    mm, sec = divmod(int(e.t), 60)
                    sim = " <span class='tag tag-sim'>SIM</span>" if e.origin == "simulated" else ""
                    a.markdown(f"<div style='border-left:4px solid {SEV_COLOR[e.severity]};padding-left:10px'>"
                               f"<b>{LABEL.get(e.type, e.type)}</b>{sim}<br>"
                               f"<span class='pill' style='background:{SEV_COLOR[e.severity]}'>{SEV_TEXT[e.severity]}</span> "
                               f"<small>{cam_of(e.camera)['name']} · {e.confidence:.0%} · {mm:02d}:{sec:02d}</small></div>",
                               unsafe_allow_html=True)
                    if b.button("Review", key=f"ev{e.id}", type="primary" if ss.selected == int(e.id) else "secondary"):
                        ss.selected = int(e.id)

        with mid:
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
            is_sim = e.origin == "simulated"
            tag = "<span class='tag tag-sim'>SIMULATED EVENT</span>" if is_sim else "<span class='tag tag-rec'>RECORDED FOOTAGE</span>"
            st.subheader(f"Verify · {LABEL.get(e.type, e.type)}")
            st.markdown(f"<span class='pill' style='background:{SEV_COLOR[e.severity]}'>{SEV_TEXT[e.severity]}</span> "
                        f"&nbsp;{cam['name']} · lane {e.lane} {tag}", unsafe_allow_html=True)
            if e.clip_path:
                st.video(e.clip_path, autoplay=True, muted=True, loop=True)
            else:
                st.markdown(f"<div class='card'>{'Simulated event: no video.' if is_sim else 'No evidence clip for this event.'}</div>",
                            unsafe_allow_html=True)
            if e.frame_path:
                with st.expander("Detection frame: what the model saw"):
                    st.image(e.frame_path)
                    st.caption("Olive boxes are tracked vehicles. Orange boxes are flagged. Yellow areas are the monitored lanes.")
            st.caption("Why flagged")
            st.write(why(e))
            st.progress(float(e.confidence), text=f"Confidence {e.confidence:.0%}")
            st.caption("Confidence is heuristic until calibrated on held-out data.")
            payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in e.to_dict().items() if k in ("id", "type", "camera", "t", "confidence", "severity", "lane")}
            if status(e.id) == "open":
                a, b = st.columns(2)
                a.button("Confirm & dispatch", key=f"ok_{e.id}", type="primary", on_click=decide, args=(int(e.id), "confirmed", payload))
                b.button("False alert", key=f"fa_{e.id}", on_click=decide, args=(int(e.id), "false_alert", payload))
            elif status(e.id) == "confirmed":
                st.success("Confirmed")
            else:
                st.warning("Marked as false alert")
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

elif view == "Footage":
    st.subheader("Footage")
    st.caption("Every video the system processed, with the model's score. Only TEST videos count for accuracy; TRAIN and VAL videos were used to fit the model.")
    vf = BASE / "videos.json"
    if not vf.exists():
        st.info("No footage loaded yet. In the notebook run tools/make_gallery.py (see the 'Show the footage in the app' cell), then upload app/data/replay/.")
    else:
        items = json.loads(vf.read_text())

        def outcome(it):
            if it.get("label") is None or it.get("flagged") is None:
                return "Unscored", GREY
            if it["flagged"]:
                return ("Caught", GREEN) if it["label"] == "accident" else ("False alarm", RED)
            return ("Missed", RED) if it["label"] == "accident" else ("Correct", GREEN)

        test = [i for i in items if i.get("split") == "test"]
        k = st.columns(4)
        kpi(k[0], "Videos", len(items), GREEN, f"{len(test)} held-out test")
        caught = sum(outcome(i)[0] == "Caught" for i in test)
        acc_t = sum(i["label"] == "accident" for i in test)
        fa = sum(outcome(i)[0] == "False alarm" for i in test)
        nor_t = sum(i["label"] == "normal" for i in test)
        kpi(k[1], "Test accidents caught", f"{caught} / {acc_t}" if test else "–", GREEN if test and caught >= acc_t / 2 else AMBER, "held-out videos only")
        kpi(k[2], "Test false alarms", f"{fa} / {nor_t}" if test else "–", GREEN if test and fa == 0 else AMBER if test else GREY, "on normal videos")
        kpi(k[3], "Missed", sum(outcome(i)[0] == "Missed" for i in test) if test else "–", GREEN, "accident videos not flagged")
        flt = st.radio("Show", ["All", "Test only", "Accident", "Normal", "Wrong"], horizontal=True, key="fflt")
        shown = [i for i in items if flt == "All" or (flt == "Test only" and i.get("split") == "test")
                 or (flt == "Accident" and i.get("label") == "accident") or (flt == "Normal" and i.get("label") == "normal")
                 or (flt == "Wrong" and outcome(i)[0] in ("Missed", "False alarm"))]
        sel = next((i for i in items if i["stem"] == ss.get("footage_sel")), None)
        if sel:
            v1, v2 = st.columns([1.3, 1], gap="large")
            with v1:
                st.video(str(BASE / "gallery" / sel["preview"]), autoplay=True, muted=True, loop=True)
                st.caption(f"{sel['video']} · preview starts at {sel['preview_start_s']} s")
            with v2:
                oc, col = outcome(sel)
                st.markdown(f"### {sel['stem']}")
                st.markdown(f"<span class='pill' style='background:{col}'>{oc}</span> "
                            f"<span class='tag tag-rec'>{(sel.get('split') or 'unsplit').upper()}</span>", unsafe_allow_html=True)
                st.write(f"Label: **{sel.get('label') or 'unknown'}** · Score: **{sel['score']}**" if sel.get("score") is not None else f"Label: **{sel.get('label') or 'unknown'}**")
                tl = sel.get("timeline")
                if tl:
                    st.caption("Accident score over the video (higher = the model thinks an accident is happening)")
                    st.line_chart(pd.DataFrame({"score": tl["p"], "threshold": [sel.get("threshold")] * len(tl["p"])}, index=tl["t"]))
        st.markdown(f"**{len(shown)} videos**")
        cols = st.columns(4)
        for n, it in enumerate(shown[:40]):
            with cols[n % 4].container(border=True):
                st.image(str(BASE / "gallery" / it["thumb"]))
                oc, col = outcome(it)
                st.markdown(f"<small>{it['stem']}</small><br><span class='pill' style='background:{col}'>{oc}</span> "
                            f"<small>{(it.get('split') or '').upper()}</small>", unsafe_allow_html=True)
                if st.button("Open", key=f"fo_{it['stem']}"):
                    ss.footage_sel = it["stem"]
                    st.rerun()

elif view == "Detector samples":
    st.subheader("Detector samples")
    st.caption("Frames and images run through the detector, with every detected vehicle boxed. This is the model's raw perception, before any incident rules.")
    jf = BASE / "images.json"
    if not jf.exists():
        st.info("No samples loaded yet. In the notebook run tools/detector_samples.py, then upload app/data/replay/.")
    else:
        data = json.loads(jf.read_text())
        items = data["items"]
        st.caption(f"Weights: {data.get('weights', '?')} · {len(items)} images")
        classes = pd.Series([c for it in items for c, n in it["counts"].items() for _ in range(n)]).value_counts() if items else pd.Series(dtype=int)
        if not classes.empty:
            st.markdown("**Vehicle classes detected across these samples**")
            st.bar_chart(classes)
        cols = st.columns(3)
        for n, it in enumerate(items):
            with cols[n % 3].container(border=True):
                st.image(str(BASE / "images" / it["image"]))
                st.caption(f"{it['name']} · {it['total']} vehicles" + (" · " + ", ".join(f"{v} {k}" for k, v in sorted(it["counts"].items(), key=lambda x: -x[1])[:3]) if it["counts"] else ""))

elif view == "Model performance":
    st.subheader("Model performance")
    st.caption("Three views of how well the system is doing: what it detected, what operators confirmed, and the offline test results.")
    inc_sim = st.checkbox("Include simulated events in these stats", value=False, key="perf_sim")
    dd = all_df if inc_sim else all_df[all_df.origin != "simulated"]

    st.markdown("### 1 · Detections in this replay")
    if dd.empty:
        st.info("No recorded detections yet. Run the pipeline on real footage and load the replay data.")
    else:
        k = st.columns(4)
        kpi(k[0], "Events detected", len(dd), GREEN, "from recorded footage" if not inc_sim else "incl. simulated")
        kpi(k[1], "Cameras / videos", f"{dd.camera.nunique()} / {dd.video.nunique() if 'video' in dd else '–'}", GREEN, "with at least one event")
        kpi(k[2], "Mean confidence", f"{dd.confidence.mean():.0%}", AMBER if dd.confidence.mean() < 0.7 else GREEN, "heuristic, uncalibrated")
        kpi(k[3], "Events with a clip", f"{dd.clip_path.notna().mean():.0%}", GREEN if dd.clip_path.notna().mean() > 0.9 else AMBER, "evidence video")
        c1, c2 = st.columns(2)
        c1.markdown("**Events by type**")
        c1.bar_chart(dd.type.map(lambda x: LABEL.get(x, x)).value_counts())
        c2.markdown("**Confidence distribution**")
        bins = pd.cut(dd.confidence, [0, .4, .5, .6, .7, .8, .9, 1.0], include_lowest=True)
        c2.bar_chart(bins.value_counts().sort_index().rename(lambda x: f"{x.left:.1f}-{x.right:.1f}"))
        per = dd.groupby("camera").agg(events=("id", "count"), mean_confidence=("confidence", "mean")).round(2)
        st.markdown("**Busiest cameras**")
        st.dataframe(per.sort_values("events", ascending=False).head(15))

    st.markdown("### 2 · Operator feedback")
    dec = pd.DataFrame([r for r in ss.log if "decision" in r])
    if dec.empty:
        st.info("Confirm or reject incidents in the Control room and the precision per incident type appears here.")
    else:
        tab = dec.groupby("type").decision.value_counts().unstack(fill_value=0)
        for col in ("confirmed", "false_alert"):
            if col not in tab:
                tab[col] = 0
        tab["precision"] = (tab["confirmed"] / (tab["confirmed"] + tab["false_alert"])).round(2)
        st.dataframe(tab[["confirmed", "false_alert", "precision"]])
        st.caption("Precision here is the share of alerts operators confirmed. It measures alert quality, not missed incidents (recall).")

    st.markdown("### 3 · Offline evaluation on labelled videos")
    rp = BASE / "eval_report.json"
    if not rp.exists():
        st.info("No evaluation loaded yet. Train/evaluate in the notebook and include the report when packaging the replay data.")
    else:
        rep = json.loads(rp.read_text())
        sources = {"evaluation": rep} if "video_level" in rep else {k: v for k, v in rep.items() if isinstance(v, dict)}
        st.caption("Computed offline on held-out videos. Small test sets have wide error bars, so read this as a pilot result.")
        for name, src in sources.items():
            st.markdown(f"**{name}**")
            vl = src.get("video_level")
            if vl:
                a_, b_ = st.columns(2)
                a_.metric("Accident videos flagged", f"{vl['accident_flagged']} / {vl['accident_videos']}")
                b_.metric("Normal videos with false alarms", f"{vl['normal_flagged']} / {vl['normal_videos']}")
                st.dataframe(pd.DataFrame(vl["per_video"]), hide_index=True)
            for key, res in src.items():
                if key == "video_level" or not isinstance(res, dict):
                    continue
                with st.expander(f"{name} · {key}", expanded=(key == "overall")):
                    if all(isinstance(v, dict) for v in res.values()):
                        st.dataframe(pd.DataFrame(res).T)
                    else:
                        st.json(res)

elif view == "Public feed":
    msg = ss.pop("toast", None)
    if msg:
        st.toast(msg)
    st.subheader("Public incident feed")
    st.caption("What drivers see: incidents the control room has confirmed and published, with a suggested action.")
    if n_sim and ss.get("show_sim", not has_rec):
        st.info("Simulated events are included. Untick the box in the sidebar to use recorded footage only.")
    pub_ids = {p["id"] for p in ss.published}
    ready = [i for i, d in ss.decisions.items() if d["decision"] == "confirmed" and i not in pub_ids]
    k = st.columns(3)
    kpi(k[0], "Live advisories", len(ss.published), GREEN if ss.published else GREY, "visible to drivers")
    kpi(k[1], "Locations affected", len({p["camera"] for p in ss.published}), AMBER if ss.published else GREY, "with an advisory")
    kpi(k[2], "Ready to publish", len(ready), MUSTARD if ready else GREY, "confirmed, not yet public")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.markdown("### Live now")
        if not ss.published:
            st.info("No live advisories. Confirm an incident in the Control room, then publish it from the verify panel or from the list on the right.")
        for p in reversed(ss.published):
            m, s = divmod(int(p["t"]), 60)
            c = cam_of(p["camera"])
            st.markdown(f"<div class='card' style='border-left:5px solid {SEV_COLOR.get(p['severity'], GREEN)}'>"
                        f"<b>{LABEL.get(p['type'], p['type'])}</b> · {c['name']}{' · lane ' + p['lane'] if p.get('lane') else ''}<br>"
                        f"{ADVICE.get(p['type'], 'Expect delays in this area.')}<br>"
                        f"<small>Published at replay {m:02d}:{s:02d}</small></div>", unsafe_allow_html=True)
            st.button("Retract", key=f"rt{p['id']}", on_click=retract, args=(p["id"],))
        pts = pd.DataFrame([{"lat": cam_of(p["camera"])["lat"], "lon": cam_of(p["camera"])["lon"]} for p in ss.published if p["camera"] in cams])
        if not pts.empty:
            st.markdown("### Where")
            st.map(pts, color=GREEN, size=400)
    with right:
        st.markdown("### Ready to publish")
        if not ready:
            st.caption("Nothing waiting. Incidents you confirm in the Control room appear here.")
        for i in ready:
            e = all_df[all_df.id == i].iloc[0]
            st.markdown(f"<div class='card'><b>{LABEL.get(e.type, e.type)}</b><br><small>{cam_of(e.camera)['name']} · {e.confidence:.0%}</small></div>",
                        unsafe_allow_html=True)
            st.button("Publish to public feed", key=f"rp{i}", type="primary", on_click=advise, args=("publish", payload_of(e)))

else:
    st.subheader("Decision log")
    st.caption("Every operator decision. Confirmed vs false alerts give a real precision figure and labelled data for retraining.")
    if ss.log:
        log = pd.DataFrame(ss.log)
        st.dataframe(log, hide_index=True)
        st.download_button("Download feedback.jsonl", "\n".join(json.dumps(r) for r in ss.log), "feedback.jsonl")
    else:
        st.info("No decisions yet.")
