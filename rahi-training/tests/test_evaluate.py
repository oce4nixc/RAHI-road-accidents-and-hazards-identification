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
