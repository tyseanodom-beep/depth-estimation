"""Write splits/train.txt, val.txt, test.txt from downloaded drives.

Test drives are held out by drive (no scene overlap with training).
Usage:  python scripts/make_splits.py --data data/kitti --preset small
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from depth.splits import build_splits  # noqa: E402
from download_kitti import PRESETS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/kitti")
ap.add_argument("--preset", choices=PRESETS, default="small")
ap.add_argument("--out", default="splits")
ap.add_argument("--static-threshold", type=float, default=2.0)
ap.add_argument("--test-every", type=int, default=5)
a = ap.parse_args()

splits = build_splits(a.data, [f"drive_{d}" for d in PRESETS[a.preset]["test"]],
                      static_threshold=a.static_threshold, test_every=a.test_every)
out = Path(a.out)
out.mkdir(exist_ok=True)
for name, lines in splits.items():
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print(f"{name}: {len(lines)} frames")
