"""Video-level accident classifier on frozen frame features (weakly supervised).

Training data is only 'this video has an accident / this video is normal'. We slide a window over each
video, then use multiple-instance learning: in accident videos only the highest-scoring windows count as
positives, every window of a normal video is a negative. Features come from train/extract_features.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def window_features(feats: np.ndarray, k: int = 8, stride: int = 2):
    """feats (T, D) -> windows (W, 2D) of mean||max over k frames, plus window start indices."""
    T = len(feats)
    starts = np.array([0]) if T <= k else np.arange(0, T - k + 1, stride)
    X = np.stack([np.concatenate([feats[s:s + k].mean(0), feats[s:s + k].max(0)]) for s in starts])
    return X, starts


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def fit_mil(train, k: int = 8, stride: int = 2, topk: int = 3, rounds: int = 2):
    """train: list of (feats, label) with label 1 = accident video, 0 = normal video."""
    wins = [(window_features(f, k, stride)[0], y) for f, y in train]
    neg = np.concatenate([w for w, y in wins if y == 0])
    acc = [w for w, y in wins if y == 1]
    if not len(neg) or not acc:
        raise ValueError("need at least one accident and one normal video")
    X = np.concatenate([neg] + acc)
    y = np.r_[np.zeros(len(neg)), np.ones(sum(len(w) for w in acc))]
    model = _model().fit(X, y)  # round 0: every window of an accident video is a (noisy) positive
    for _ in range(rounds):
        pos = [w[np.argsort(model.predict_proba(w)[:, 1])[-topk:]] for w in acc]
        X = np.concatenate([neg] + pos)
        y = np.r_[np.zeros(len(neg)), np.ones(sum(len(p) for p in pos))]
        model = _model().fit(X, y)
    return model


def window_probs(model, feats, k: int = 8, stride: int = 2):
    X, starts = window_features(feats, k, stride)
    return model.predict_proba(X)[:, 1], starts


def video_score(model, feats, k: int = 8, stride: int = 2) -> float:
    return float(window_probs(model, feats, k, stride)[0].max())


def best_threshold(scores, labels) -> float:
    """Threshold with the best F1 on (validation) videos; ties go to the higher threshold."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    best, best_f1 = 0.5, -1.0
    for t in np.unique(scores):
        pred = scores >= t
        tp, fp, fn = (pred & (labels == 1)).sum(), (pred & (labels == 0)).sum(), (~pred & (labels == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 >= best_f1:
            best, best_f1 = float(t), f1
    return best


def auc(scores, labels):
    return float(roc_auc_score(labels, scores)) if len(set(labels)) > 1 else None
