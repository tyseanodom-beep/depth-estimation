"""Train depth + pose networks.

Usage:  python scripts/train.py --data data/kitti --out runs/run1 --epochs 20 --wandb
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from depth.trainer import Config, Trainer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/kitti")
ap.add_argument("--splits", default="splits")
ap.add_argument("--out", default="runs/run1")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--lr-step", type=int, default=15)
ap.add_argument("--batch-size", type=int, default=12)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--layers", type=int, choices=(18, 50), default=18)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--no-pretrained", action="store_true")
ap.add_argument("--wandb", action="store_true")
ap.add_argument("--resume", default=None, help="path to last.pt to continue a run")
ap.add_argument("--max-steps", type=int, default=None)
a = ap.parse_args()

cfg = Config(data_root=a.data, split_dir=a.splits, out_dir=a.out, epochs=a.epochs, lr_step=a.lr_step,
             batch_size=a.batch_size, lr=a.lr, num_layers=a.layers, workers=a.workers,
             pretrained=not a.no_pretrained, wandb=a.wandb, max_steps=a.max_steps)
result = Trainer(cfg).fit(resume=a.resume)
print(f"best validation loss: {result['best_val']:.4f}  checkpoints in {a.out}")
