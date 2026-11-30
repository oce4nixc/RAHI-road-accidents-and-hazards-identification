"""Train + evaluate the accident classifier on extracted features. Labels come from the file name:
accident_*.mp4 = accident video, normal_*.mp4 = normal video. The split is BY VIDEO.

  python train/train_accident_clf.py --features features --model models/accident_clf.joblib --report runs/clf/eval_report.json
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rahi.collision import auc, best_threshold, fit_mil, video_score, window_probs  # noqa: E402


def run(feats: dict, labels: dict, k=8, stride=2, seed=0):
    names = sorted(feats)
    y = np.array([labels[n] for n in names])
    tr, te = train_test_split(names, test_size=0.25, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.2, stratify=[labels[n] for n in tr], random_state=seed)
    model = fit_mil([(feats[n], labels[n]) for n in tr], k, stride)
    thr = best_threshold([video_score(model, feats[n], k, stride) for n in va], [labels[n] for n in va])
    rows, tp, fp, fn, tn = [], 0, 0, 0, 0
    scores = [video_score(model, feats[n], k, stride) for n in te]
    for n, sc in zip(te, scores):
        flagged = sc >= thr
        tp += flagged and labels[n] == 1
        fp += flagged and labels[n] == 0
        fn += (not flagged) and labels[n] == 1
        tn += (not flagged) and labels[n] == 0
        rows.append({"video": n, "label": "accident" if labels[n] else "normal", "alerts": int(flagged),
                     "first_alert_s": None, "score": round(sc, 3)})
    n_acc, n_norm = tp + fn, fp + tn
    report = {"video_level": {"accident_videos": int(n_acc), "accident_flagged": int(tp), "recall": round(tp / n_acc, 3) if n_acc else None,
                              "normal_videos": int(n_norm), "normal_flagged": int(fp), "false_alarm_rate": round(fp / n_norm, 3) if n_norm else None,
                              "per_video": rows},
              "classifier": {"test_videos": len(te), "val_videos": len(va), "train_videos": len(tr), "threshold": round(thr, 3),
                             "auc": auc(scores, [labels[n] for n in te]),
                             "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                             "recall": round(tp / n_acc, 3) if n_acc else None,
                             "note": "Frozen ResNet18 features + multiple-instance logistic regression; split by video."}}
    splits = {**{n: "train" for n in tr}, **{n: "val" for n in va}, **{n: "test" for n in te}}
    return model, thr, report, splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--model", default="models/accident_clf.joblib")
    ap.add_argument("--report", default="runs/clf/eval_report.json")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    fdir = Path(a.features)
    feats = {p.stem: np.load(p) for p in fdir.glob("*.npy")}
    labels = {n: 1 if n.startswith("accident") else 0 for n in feats}
    print(f"{len(feats)} videos: {sum(labels.values())} accident, {len(feats) - sum(labels.values())} normal")
    model, thr, report, splits = run(feats, labels, a.k, a.stride)
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "thr": thr, "k": a.k, "stride": a.stride}, a.model)
    json.dump(report, open(a.report, "w"), indent=2)
    (Path(a.report).parent / "splits.json").write_text(json.dumps(splits, indent=1))
    c = report["classifier"]
    print(f"held-out test ({c['test_videos']} videos): precision={c['precision']} recall={c['recall']} auc={c['auc']} thr={c['threshold']}")


if __name__ == "__main__":
    main()
