import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
from rahi.collision import fit_mil, video_score, window_probs  # noqa: E402
from train_accident_clf import run  # noqa: E402


def fake_video(rng, accident: bool, T=60, D=64):
    f = rng.normal(size=(T, D)).astype(np.float32)
    if accident:  # a short burst of shifted features somewhere in the video
        s = int(rng.integers(5, T - 15))
        f[s:s + 8, :10] += 3.0
    return f


def dataset(n=24, seed=0):
    rng = np.random.default_rng(seed)
    feats, labels = {}, {}
    for i in range(n):
        acc = i % 2 == 0
        name = f"{'accident' if acc else 'normal'}_{i}"
        feats[name], labels[name] = fake_video(rng, acc), int(acc)
    return feats, labels


def test_mil_finds_the_short_burst():
    feats, labels = dataset()
    model = fit_mil([(feats[n], labels[n]) for n in feats], k=8, stride=2)
    rng = np.random.default_rng(99)
    acc, norm = fake_video(rng, True), fake_video(rng, False)
    assert video_score(model, acc) > video_score(model, norm)
    probs, starts = window_probs(model, acc)
    assert len(probs) == len(starts)


def test_split_is_by_video_and_report_shape():
    feats, labels = dataset(32)
    model, thr, rep, splits = run(feats, labels)
    assert set(splits.values()) == {"train", "val", "test"}
    vl = rep["video_level"]
    assert vl["accident_videos"] + vl["normal_videos"] == rep["classifier"]["test_videos"]
    assert rep["classifier"]["auc"] is None or rep["classifier"]["auc"] > 0.7
    assert 0 <= thr <= 1
