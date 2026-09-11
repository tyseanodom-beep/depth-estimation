"""Build train/val/test frame lists from downloaded KITTI raw drives."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image


def frame_indices(drive_dir: Path, cam: str = "image_02") -> list:
    return sorted(int(p.stem) for p in (drive_dir / cam / "data").glob("*.png"))


def motion_scores(drive_dir: Path, indices: list, cam: str = "image_02") -> dict:
    """Mean absolute grey-level change between consecutive frames on 64x20 thumbnails."""
    thumbs = {}
    for i in indices:
        img = Image.open(drive_dir / cam / "data" / f"{i:010d}.png").convert("L").resize((64, 20))
        thumbs[i] = np.asarray(img, dtype=np.float32)
    return {i: float(np.abs(thumbs[i] - thumbs[i - 1]).mean())
            for i in indices if i - 1 in thumbs}


def training_frames(drive_dir: Path, static_threshold: float = 2.0) -> list:
    """Frames with both neighbours present, skipping frames where the camera is not moving.

    A stationary car gives no parallax, which teaches the network nothing and
    is a known failure mode for self-supervised depth.
    """
    idx = frame_indices(drive_dir)
    have = set(idx)
    scores = motion_scores(drive_dir, idx)
    keep = []
    for i in idx:
        if i - 1 not in have or i + 1 not in have:
            continue
        if min(scores.get(i, 0.0), scores.get(i + 1, 0.0)) < static_threshold:
            continue
        keep.append(i)
    return keep


def test_frames(drive_dir: Path, every: int = 5) -> list:
    """Every Nth frame that has both an image and a LiDAR scan."""
    velo = drive_dir / "velodyne_points" / "data"
    return [i for i in frame_indices(drive_dir)[::every] if (velo / f"{i:010d}.bin").exists()]


def drive_dirs(data_root: Path) -> list:
    return sorted(p for p in Path(data_root).glob("*/*_sync") if (p / "image_02" / "data").is_dir())


def build_splits(data_root: str | Path, test_drives: list, val_fraction: float = 0.1,
                 static_threshold: float = 2.0, test_every: int = 5, seed: int = 0) -> dict:
    """Split by *drive* for test (no scene overlap) and by frame for train/val."""
    root = Path(data_root)
    train, test = [], []
    for d in drive_dirs(root):
        rel = f"{d.parent.name}/{d.name}"
        if any(t in d.name for t in test_drives):
            test += [f"{rel} {i} l" for i in test_frames(d, test_every)]
        else:
            train += [f"{rel} {i} l" for i in training_frames(d, static_threshold)]
    rng = random.Random(seed)
    rng.shuffle(train)
    n_val = max(1, int(len(train) * val_fraction)) if train else 0
    return {"train": sorted(train[n_val:]), "val": sorted(train[:n_val]), "test": sorted(test)}
