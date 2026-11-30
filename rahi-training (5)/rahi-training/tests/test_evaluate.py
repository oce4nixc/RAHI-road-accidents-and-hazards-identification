import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from evaluate import evaluate  # noqa: E402

GT = {"videos": {"a.mp4": {"duration_s": 3600, "tags": ["night"]}, "b.mp4": {"duration_s": 3600, "tags": ["day"]}},
      "events": [{"video": "a.mp4", "type": "stalled_vehicle", "t_start": 10, "t_end": 60},
                 {"video": "b.mp4", "type": "stalled_vehicle", "t_start": 100, "t_end": 150}]}


def test_precision_recall_and_false_alerts():
    preds = [{"video": "a.mp4", "type": "stalled_vehicle", "t": 25, "confidence": 0.9},
             {"video": "a.mp4", "type": "stalled_vehicle", "t": 40, "confidence": 0.8},   # duplicate
             {"video": "b.mp4", "type": "stalled_vehicle", "t": 500, "confidence": 0.7}]  # false alert
    r = evaluate(preds, GT)["stalled_vehicle"]
    assert (r["tp"], r["fp"], r["duplicates"]) == (1, 1, 1)
    assert r["recall"] == 0.5 and r["precision"] == 0.5
    assert r["false_alerts_per_hour"] == 0.5 and r["median_delay_s"] == 15


def test_threshold_and_slice():
    preds = [{"video": "a.mp4", "type": "stalled_vehicle", "t": 25, "confidence": 0.4}]
    assert evaluate(preds, GT, thr=0.5)["stalled_vehicle"]["tp"] == 0
    assert evaluate(preds, GT, tag="night")["stalled_vehicle"]["recall"] == 1.0


def test_video_level():
    from evaluate import video_level
    gt = {"videos": {"accident_1.mp4": {"duration_s": 60, "label": "accident"},
                     "accident_2.mp4": {"duration_s": 60, "label": "accident"},
                     "normal_1.mp4": {"duration_s": 60, "label": "normal"}}}
    preds = [{"video": "accident_1.mp4", "type": "stalled_vehicle", "t": 12.0, "confidence": 0.8},
             {"video": "normal_1.mp4", "type": "wrong_way", "t": 5.0, "confidence": 0.3}]
    r = video_level(preds, gt)
    assert (r["accident_flagged"], r["recall"], r["normal_flagged"]) == (1, 0.5, 1)
    assert video_level(preds, gt, thr=0.5)["normal_flagged"] == 0
