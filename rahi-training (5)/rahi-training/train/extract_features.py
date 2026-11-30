"""Frame features for the accident classifier: frozen ResNet18, ~2 frames per second.

  python train/extract_features.py --videos videos_eval/*.mp4 --out features
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default="features")
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-seconds", type=float, default=120)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    import torch
    from torchvision.models import ResNet18_Weights, resnet18
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for v in a.videos:
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(int(round(fps / a.fps)), 1)
        frames, k = [], 0
        while len(frames) < a.max_seconds * a.fps and cap.grab():
            if k % step == 0:
                ok, f = cap.retrieve()
                if ok:
                    frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224)))
            k += 1
        cap.release()
        if not frames:
            print("skip (no frames):", v)
            continue
        feats = []
        with torch.no_grad():
            for i in range(0, len(frames), 64):
                x = torch.from_numpy(np.stack(frames[i:i + 64])).permute(0, 3, 1, 2).float().div(255).to(dev)
                feats.append(net((x - mean) / std).cpu().numpy())
        feats = np.concatenate(feats).astype(np.float32)
        stem = Path(v).stem
        np.save(out / f"{stem}.npy", feats)
        index[stem] = {"video": Path(v).name, "sample_fps": fps / step, "frames": len(feats)}
        print(f"{stem}: {feats.shape}")
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
