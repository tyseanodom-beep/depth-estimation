"""Standard monocular depth metrics (Eigen et al.) with Garg crop and median scaling."""
from __future__ import annotations

import numpy as np
from PIL import Image

METRIC_NAMES = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]


def compute_errors(gt: np.ndarray, pred: np.ndarray) -> dict:
    thresh = np.maximum(gt / pred, pred / gt)
    return {
        "abs_rel": float(np.mean(np.abs(gt - pred) / gt)),
        "sq_rel": float(np.mean((gt - pred) ** 2 / gt)),
        "rmse": float(np.sqrt(np.mean((gt - pred) ** 2))),
        "rmse_log": float(np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2))),
        "a1": float(np.mean(thresh < 1.25)),
        "a2": float(np.mean(thresh < 1.25 ** 2)),
        "a3": float(np.mean(thresh < 1.25 ** 3)),
    }


def garg_crop(h: int, w: int) -> np.ndarray:
    """Boolean mask of the crop from Garg et al. (2016) used in KITTI evaluation."""
    mask = np.zeros((h, w), dtype=bool)
    mask[int(0.40810811 * h):int(0.99189189 * h), int(0.03594771 * w):int(0.96405229 * w)] = True
    return mask


def resize_to(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR))


def evaluate_frame(gt_depth: np.ndarray, pred_disp: np.ndarray, median_scaling: bool = True,
                   min_depth: float = 1e-3, max_depth: float = 80.0):
    """Compare a predicted disparity map against sparse LiDAR depth.

    Returns (errors dict, scale ratio). Self-supervised monocular depth is
    only defined up to scale, so predictions are median-scaled per image.
    """
    h, w = gt_depth.shape
    pred_depth = 1.0 / np.maximum(resize_to(pred_disp, h, w), 1e-8)
    mask = (gt_depth > min_depth) & (gt_depth < max_depth) & garg_crop(h, w)
    gt, pred = gt_depth[mask], pred_depth[mask]
    ratio = float(np.median(gt) / np.median(pred)) if median_scaling else 1.0
    pred = np.clip(pred * ratio, min_depth, max_depth)
    return compute_errors(gt, pred), ratio


def mean_errors(rows: list) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in METRIC_NAMES}


def markdown_table(errors: dict) -> str:
    head = "| abs rel | sq rel | RMSE | RMSE log | δ<1.25 | δ<1.25² | δ<1.25³ |"
    sep = "|---|---|---|---|---|---|---|"
    row = "| " + " | ".join(f"{errors[k]:.3f}" for k in METRIC_NAMES) + " |"
    return "\n".join([head, sep, row])
