# Rahi: training and detection pipeline

Road accident and hazard identification on existing CCTV.

```
video -> YOLO detector -> ByteTrack -> rule engine -> events.jsonl + evidence clips -> evaluate.py
```

## Colab
Open `notebooks/rahi_colab.ipynb` in Colab (T4 GPU), set `REPO`, run top to bottom.

## Setup
```
pip install -r requirements.txt
python -m pytest -q          # rule engine + evaluator tests (no GPU, no video needed)
```

## Status
| Piece | State |
|---|---|
| Rule engine (stalled vehicle, abnormal stop, wrong-way, queue suppression) | Written, unit-tested on synthetic tracks |
| Evaluator (precision, recall, false alerts/hour, delay, day/night slices) | Written, unit-tested |
| Video pipeline + clip recorder + camera-shake compensation | Runs end to end on a real clip (Colab T4) |
| Detector training script | Written, **not yet run** |
| Collision, red-light, helmet, lane-change, emergency vehicle | Not started |

Confidence scores are heuristic. Report them as uncalibrated until you fit them on held-out data.

## Workflow
1. **Get footage.** Fixed-camera clips, a few hours across day, night and rain. Public sets (DoTA, CADP, AI City anomaly track, IDD) plus a small amount of Indian CCTV-style footage you label yourself. Check each licence.
2. **Zero-shot baseline first.** Run `yolov8s.pt` (COCO) on 2-3 clips. COCO has no auto-rickshaw, so expect misses. That gap is your fine-tuning story.
3. **Draw lanes.** Locally: `python tools/draw_lanes.py --video clip.mp4` (needs a mouse window, so it does not work in Colab). In Colab use the grid-frame cell in `notebooks/rahi_colab.ipynb` and type the coordinates into `configs/rahi.yaml`.
4. **Run.** `python -m rahi.pipeline --video clip.mp4 --camera highway_demo --out runs/demo`
5. **Label ground truth** for event times (`t_start`, `t_end`) in the format shown in `eval/evaluate.py`.
6. **Score.** `python eval/evaluate.py --gt gt.json --pred runs/demo/events.jsonl --sweep`
7. **Fine-tune the detector.** Fill `data/detector/` per `data/rahi_detector.yaml`, then `python train/train_detector.py`. Re-run steps 4-6 with `--weights runs/train/rahi_det/weights/best.pt` and compare.

## Rules for honest accuracy numbers
- Split train/val/test **by camera or scene**, never by random frame.
- Report event-level precision, recall and **false alerts per camera-hour**, plus day/night/rain slices.
- Tune thresholds on val clips only. Quote the test score once.
- Prediction = risk scoring (hard braking, near-misses, stop frequency per junction), not crash forecasting.

## Tuning notes
- Speeds are in box-heights per second, so thresholds roughly survive perspective. Re-check per camera.
- A stopped vehicle is ignored when most vehicles in its lane are also stopped (queue or red light). Mark signal-stop zones `live: false`.
- Camera shake or PTZ movement breaks lane polygons: use fixed cameras for the demo.

## Control-room app (replay mode)
```
cd app && pip install -r requirements.txt && streamlit run app.py
```
- No data? It runs on a synthetic demo set (`app/data/demo/`).
- Real data: run the pipeline, then `python tools/prepare_replay.py --events runs/lanes/events.jsonl --out app/data/replay` and commit `app/data/replay/`.
- Camera coordinates: edit `app/data/cameras.json` (the shipped ones are demo locations).
- Deploy: Streamlit Community Cloud, main file `rahi-training/app/app.py`. Add a `.streamlit/config.toml` (copy `app/.streamlit/config.toml`) at the repo root for the dark theme.
- Operator decisions are saved to `app/data/feedback.jsonl` locally (ephemeral on Streamlit Cloud; use the Decision log download).

## More datasets (replay with many cameras)
Put clips in Drive `rahi_videos/` named `accident_*.mp4` / `normal_*.mp4`, run the "Many videos" cells in the notebook, then upload `app/data/replay/`. Each video becomes a camera (placeholder map location, marked as such). Candidate sources: TAD (freeway accident surveillance), Iowa DOT / AI City anomaly clips (stalled vehicles, needs registration), Highway Traffic Videos (Kaggle, normal traffic), and your own phone clips from a safe vantage point. Check each licence and terms.

## Accident classifier (trainable part)
Frozen ResNet18 frame features -> sliding windows -> multiple-instance logistic regression, trained on video-level labels (`accident_*` / `normal_*`). `train/extract_features.py` -> `train/train_accident_clf.py` -> `tools/classify_videos.py`. The split is by video. Trained on freeway-camera data it will not transfer cleanly to Indian roads without Indian footage.

## What shows up in the app
- **Control room:** each incident has an evidence clip with the model's overlay drawn on it (lanes, tracked vehicles, flagged vehicle) and a detection frame.
- **Footage:** thumbnail + preview of every processed video, the accident-score timeline, and Caught / Missed / False alarm / Correct badges. Only TEST videos count.
- **Detector samples:** frames run through the detector with all vehicles boxed.
