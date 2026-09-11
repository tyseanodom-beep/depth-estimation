"""Evaluate a checkpoint on held-out drives against LiDAR ground truth.

Protocol: Garg crop, depth capped at 80 m, per-image median scaling.
Writes results/metrics.json, results/metrics.md and sample images.
Usage:  python scripts/evaluate.py --data data/kitti --checkpoint runs/run1/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from depth.datasets import read_split  # noqa: E402
from depth.kitti_utils import velo_to_depth_map  # noqa: E402
from depth.layers import disp_to_depth  # noqa: E402
from depth.metrics import evaluate_frame, markdown_table, mean_errors  # noqa: E402
from depth.trainer import load_depth_model  # noqa: E402
from depth.visualize import colorize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/kitti")
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--split", default="splits/test.txt")
ap.add_argument("--out", default="results")
ap.add_argument("--samples", type=int, default=6)
a = ap.parse_args()

model, cfg, device = load_depth_model(a.checkpoint)
h, w = cfg.get("height", 192), cfg.get("width", 640)
lines = read_split(a.split)
out = Path(a.out)
(out / "samples").mkdir(parents=True, exist_ok=True)
rows, ratios = [], []
sample_every = max(1, len(lines) // max(a.samples, 1))

for n, line in enumerate(lines):
    folder, idx, _ = line.split()
    drive = Path(a.data) / folder
    img = Image.open(drive / "image_02" / "data" / f"{int(idx):010d}.png").convert("RGB")
    x = torch.from_numpy(np.asarray(img.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.)
    x = x.permute(2, 0, 1)[None].to(device)
    with torch.no_grad():
        disp, _ = disp_to_depth(model(x)[("disp", 0)], cfg.get("min_depth", 0.1), cfg.get("max_depth", 100.0))
    disp = disp[0, 0].cpu().numpy()
    gt = velo_to_depth_map(drive.parent, drive / "velodyne_points" / "data" / f"{int(idx):010d}.bin")
    errors, ratio = evaluate_frame(gt, disp)
    rows.append(errors); ratios.append(ratio)
    if n % sample_every == 0 and len(list((out / "samples").glob("*.png"))) < a.samples:
        vis = np.asarray(Image.fromarray(colorize(disp)).resize(img.size, Image.BILINEAR))
        Image.fromarray(np.vstack([np.asarray(img), vis])).save(out / "samples" / f"{n:04d}.png")
    if (n + 1) % 50 == 0:
        print(f"{n + 1}/{len(lines)}", flush=True)

metrics = mean_errors(rows)
ratios = np.array(ratios)
report = {"frames": len(rows), "checkpoint": a.checkpoint, "metrics": metrics,
          "scale_ratio_median": float(np.median(ratios)), "scale_ratio_std": float(ratios.std() / np.median(ratios))}
(out / "metrics.json").write_text(json.dumps(report, indent=2))
table = markdown_table(metrics)
(out / "metrics.md").write_text(
    f"Held-out KITTI drives, {len(rows)} frames, LiDAR ground truth, Garg crop, 80 m cap, median scaling.\n\n"
    f"{table}\n")
print(table)
print(f"\nSaved to {out}/metrics.json, {out}/metrics.md and {out}/samples/")
