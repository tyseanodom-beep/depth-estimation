"""Predict depth for your own images: python scripts/predict.py --checkpoint best.pt img1.jpg folder/ ..."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from depth.trainer import load_depth_model  # noqa: E402
from depth.visualize import colorize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--out", default="predictions")
ap.add_argument("inputs", nargs="+")
a = ap.parse_args()

model, cfg, device = load_depth_model(a.checkpoint)
h, w = cfg.get("height", 192), cfg.get("width", 640)
paths = []
for p in map(Path, a.inputs):
    paths += sorted(q for q in p.iterdir() if q.suffix.lower() in {".png", ".jpg", ".jpeg"}) if p.is_dir() else [p]
Path(a.out).mkdir(exist_ok=True)
for p in paths:
    img = Image.open(p).convert("RGB")
    x = torch.from_numpy(np.asarray(img.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.)
    with torch.no_grad():
        disp = model(x.permute(2, 0, 1)[None].to(device))[("disp", 0)][0, 0].cpu().numpy()
    vis = Image.fromarray(colorize(disp)).resize(img.size, Image.BILINEAR)
    Image.fromarray(np.vstack([np.asarray(img), np.asarray(vis)])).save(Path(a.out) / f"{p.stem}_depth.png")
    print(f"saved {a.out}/{p.stem}_depth.png")
