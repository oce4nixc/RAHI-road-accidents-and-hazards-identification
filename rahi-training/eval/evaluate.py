"""Event-level evaluation: precision, recall, false alerts per hour, detection delay.

Ground truth JSON:
  {"videos": {"cam1_night.mp4": {"duration_s": 3600, "camera": "cam1", "tags": ["night", "rain"]}},
   "events": [{"video": "cam1_night.mp4", "type": "stalled_vehicle", "t_start": 12.0, "t_end": 80.0}]}
Predictions: events.jsonl from rahi.pipeline (fields: video, type, t, confidence).

  python eval/evaluate.py --gt gt.json --pred runs/demo/events.jsonl --sweep
"""
import argparse
import json
import statistics


def evaluate(preds, gt, thr=0.0, tol=3.0, tag=None):
    videos = {k: v for k, v in gt["videos"].items() if tag is None or tag in v.get("tags", [])}
    hours = sum(v["duration_s"] for v in videos.values()) / 3600 or float("nan")
    types = sorted({e["type"] for e in gt["events"]} | {p["type"] for p in preds})
    out = {}
    for typ in types:
        g = [e for e in gt["events"] if e["type"] == typ and e["video"] in videos]
        p = sorted((x for x in preds if x["type"] == typ and x["video"] in videos and x["confidence"] >= thr),
                   key=lambda x: x["t"])
        matched, delays, fp, dup = set(), [], 0, 0
        for pr in p:
            hits = [i for i, e in enumerate(g) if e["video"] == pr["video"]
                    and e["t_start"] - tol <= pr["t"] <= e["t_end"] + tol]
            free = [i for i in hits if i not in matched]
            if free:
                matched.add(free[0])
                delays.append(pr["t"] - g[free[0]]["t_start"])
            elif hits:
                dup += 1  # repeat alert for an event already caught
            else:
                fp += 1
        tp = len(matched)
        out[typ] = {"gt": len(g), "tp": tp, "fp": fp, "duplicates": dup,
                    "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                    "recall": round(tp / len(g), 3) if g else None,
                    "false_alerts_per_hour": round(fp / hours, 2) if hours == hours else None,
                    "median_delay_s": round(statistics.median(delays), 1) if delays else None}
    return out


def video_level(preds, gt, thr=0.0):
    """Did the system raise at least one alert on each video? Needs "label": "accident"|"normal" per video."""
    rows, tp, pos, fa, neg = [], 0, 0, 0, 0
    for name, v in gt["videos"].items():
        if "label" not in v:
            continue
        hits = sorted((p["t"], p["type"]) for p in preds if p["video"] == name and p["confidence"] >= thr)
        flagged = bool(hits)
        if v["label"] == "accident":
            pos, tp = pos + 1, tp + flagged
        else:
            neg, fa = neg + 1, fa + flagged
        rows.append({"video": name, "label": v["label"], "alerts": len(hits),
                     "first_alert_s": round(hits[0][0], 1) if hits else None})
    return {"accident_videos": pos, "accident_flagged": tp, "recall": round(tp / pos, 3) if pos else None,
            "normal_videos": neg, "normal_flagged": fa, "false_alarm_rate": round(fa / neg, 3) if neg else None,
            "per_video": rows}


def show(title, res):
    print(f"\n== {title}")
    print(f"{'type':18}{'gt':>5}{'tp':>5}{'fp':>5}{'prec':>8}{'recall':>8}{'FA/hr':>8}{'delay_s':>9}")
    for t, r in res.items():
        print(f"{t:18}{r['gt']:>5}{r['tp']:>5}{r['fp']:>5}{str(r['precision']):>8}{str(r['recall']):>8}"
              f"{str(r['false_alerts_per_hour']):>8}{str(r['median_delay_s']):>9}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--tol", type=float, default=3.0, help="seconds of slack around a GT event")
    ap.add_argument("--thr", type=float, default=0.0, help="confidence threshold")
    ap.add_argument("--sweep", action="store_true", help="precision/recall across thresholds")
    ap.add_argument("--out", default=None)
    ap.add_argument("--video-level", action="store_true", help="accident-vs-normal video check")
    a = ap.parse_args()
    gt = json.load(open(a.gt))
    preds = [json.loads(l) for l in open(a.pred) if l.strip()]
    if a.video_level:
        r = video_level(preds, gt, a.thr)
        print(f"accident videos flagged: {r['accident_flagged']}/{r['accident_videos']} (recall {r['recall']})")
        print(f"normal videos flagged:   {r['normal_flagged']}/{r['normal_videos']} (false-alarm rate {r['false_alarm_rate']})")
        for row in r["per_video"]:
            print(f"  {row['video']:40} {row['label']:9} alerts={row['alerts']:<3} first={row['first_alert_s']}")
        if a.out:
            json.dump({"video_level": r}, open(a.out, "w"), indent=2)
        return
    report = {"overall": evaluate(preds, gt, a.thr, a.tol)}
    show("overall", report["overall"])
    for tag in sorted({t for v in gt["videos"].values() for t in v.get("tags", [])}):
        report[f"tag:{tag}"] = evaluate(preds, gt, a.thr, a.tol, tag)
        show(f"slice: {tag}", report[f"tag:{tag}"])
    if a.sweep:
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            report[f"thr:{thr}"] = evaluate(preds, gt, thr, a.tol)
            show(f"threshold {thr}", report[f"thr:{thr}"])
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
