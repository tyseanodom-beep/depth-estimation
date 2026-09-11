"""KITTI raw monocular video dataset: target frame plus its temporal neighbours."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

# KITTI intrinsics normalised by image size (shared across the raw dataset's rectified cameras)
KITTI_K = np.array([[0.58, 0, 0.5, 0],
                    [0, 1.92, 0.5, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]], dtype=np.float32)


def read_split(path: str | Path) -> list:
    return [l.strip() for l in Path(path).read_text().splitlines() if l.strip()]


class KITTIRawDataset(Dataset):
    """Each item: ("color", f, s) and ("color_aug", f, s) tensors plus ("K", 0), ("inv_K", 0).

    f in frame_ids (0 = target, -1/+1 = neighbours); s is the scale (1/2**s).
    Source frames are only provided at full resolution because the loss is
    computed at full resolution; the target is provided at every scale for the
    edge-aware smoothness term.
    """

    def __init__(self, data_root: str | Path, lines: list, height: int = 192, width: int = 640,
                 frame_ids=(0, -1, 1), num_scales: int = 4, is_train: bool = False):
        self.root = Path(data_root)
        self.lines = lines
        self.h, self.w = height, width
        self.frame_ids = tuple(frame_ids)
        self.num_scales = num_scales
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.lines)

    def image_path(self, folder: str, idx: int, side: str = "l") -> Path:
        cam = "image_02" if side == "l" else "image_03"
        return self.root / folder / cam / "data" / f"{idx:010d}.png"

    def _jitter_fn(self):
        b, c, s, hue = (0.8, 1.2), (0.8, 1.2), (0.8, 1.2), (-0.1, 0.1)
        order, bf, cf, sf, hf = transforms.ColorJitter.get_params(b, c, s, hue)

        def apply(img):
            for fn in order:
                if fn == 0:
                    img = TF.adjust_brightness(img, bf)
                elif fn == 1:
                    img = TF.adjust_contrast(img, cf)
                elif fn == 2:
                    img = TF.adjust_saturation(img, sf)
                else:
                    img = TF.adjust_hue(img, hf)
            return img
        return apply

    def __getitem__(self, i: int) -> dict:
        folder, idx, side = self.lines[i].split()
        idx = int(idx)
        flip = self.is_train and random.random() > 0.5
        jitter = self._jitter_fn() if self.is_train and random.random() > 0.5 else None

        item = {}
        for f in self.frame_ids:
            img = Image.open(self.image_path(folder, idx + f, side)).convert("RGB")
            if flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            for s in (range(self.num_scales) if f == 0 else [0]):
                im = img.resize((self.w // 2 ** s, self.h // 2 ** s), Image.LANCZOS)
                item[("color", f, s)] = TF.to_tensor(im)
                item[("color_aug", f, s)] = TF.to_tensor(jitter(im)) if jitter else item[("color", f, s)]

        K = KITTI_K.copy()
        K[0, :] *= self.w
        K[1, :] *= self.h
        item[("K", 0)] = torch.from_numpy(K)
        item[("inv_K", 0)] = torch.from_numpy(np.linalg.pinv(K).astype(np.float32))
        return item
