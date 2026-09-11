"""Colour-mapped disparity images for logs, README figures and predictions."""
from __future__ import annotations

import numpy as np


def colorize(disp: np.ndarray, cmap: str = "magma") -> np.ndarray:
    """Disparity (H, W) -> uint8 RGB. Near = bright, far = dark (normalised to the 95th percentile)."""
    from matplotlib import colormaps

    vmax = np.percentile(disp, 95)
    norm = np.clip((disp - disp.min()) / (vmax - disp.min() + 1e-8), 0, 1)
    return (colormaps[cmap](norm)[..., :3] * 255).astype(np.uint8)
