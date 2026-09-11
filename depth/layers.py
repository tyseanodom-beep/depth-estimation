"""Geometry and loss building blocks for self-supervised depth.

All camera maths uses 4x4 homogeneous matrices and intrinsics K that are
already scaled to the resolution of the tensors they are used with.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def disp_to_depth(disp: torch.Tensor, min_depth: float = 0.1, max_depth: float = 100.0):
    """Map the network's sigmoid output (0..1) to a disparity range and a depth.

    Returns (scaled_disp, depth). depth = 1 / scaled_disp lies in [min_depth, max_depth].
    """
    min_disp, max_disp = 1.0 / max_depth, 1.0 / min_depth
    scaled_disp = min_disp + (max_disp - min_disp) * disp
    return scaled_disp, 1.0 / scaled_disp


# ----------------------------------------------------------------------------- pose
def rot_from_axisangle(vec: torch.Tensor) -> torch.Tensor:
    """Axis-angle (B, 1, 3) -> rotation as a 4x4 homogeneous matrix (B, 4, 4) (Rodrigues)."""
    angle = torch.norm(vec, p=2, dim=2, keepdim=True)          # (B,1,1)
    axis = vec / (angle + 1e-7)
    ca, sa = torch.cos(angle), torch.sin(angle)
    c = 1 - ca
    x, y, z = axis[..., 0:1], axis[..., 1:2], axis[..., 2:3]    # (B,1,1)
    xs, ys, zs = x * sa, y * sa, z * sa
    xc, yc, zc = x * c, y * c, z * c
    xyc, yzc, zxc = x * yc, y * zc, z * xc

    rot = torch.zeros((vec.shape[0], 4, 4), device=vec.device, dtype=vec.dtype)
    rot[:, 0, 0] = (x * xc + ca).reshape(-1)
    rot[:, 0, 1] = (xyc - zs).reshape(-1)
    rot[:, 0, 2] = (zxc + ys).reshape(-1)
    rot[:, 1, 0] = (xyc + zs).reshape(-1)
    rot[:, 1, 1] = (y * yc + ca).reshape(-1)
    rot[:, 1, 2] = (yzc - xs).reshape(-1)
    rot[:, 2, 0] = (zxc - ys).reshape(-1)
    rot[:, 2, 1] = (yzc + xs).reshape(-1)
    rot[:, 2, 2] = (z * zc + ca).reshape(-1)
    rot[:, 3, 3] = 1
    return rot


def translation_matrix(t: torch.Tensor) -> torch.Tensor:
    """Translation (B, 1, 3) -> 4x4 homogeneous matrix (B, 4, 4)."""
    T = torch.eye(4, device=t.device, dtype=t.dtype).repeat(t.shape[0], 1, 1)
    T[:, :3, 3] = t.reshape(-1, 3)
    return T


def transformation_from_parameters(axisangle: torch.Tensor, translation: torch.Tensor,
                                   invert: bool = False) -> torch.Tensor:
    """Build the 4x4 camera motion from the pose network output.

    The pose network always sees frames in temporal order. For a source frame
    *before* the target we therefore invert the predicted motion.
    """
    R = rot_from_axisangle(axisangle)
    t = translation.clone()
    if invert:
        R = R.transpose(1, 2)
        t = -t
    T = translation_matrix(t)
    return torch.matmul(R, T) if invert else torch.matmul(T, R)


# ----------------------------------------------------------------------------- warping
def pixel_grid(b: int, h: int, w: int, device, dtype) -> torch.Tensor:
    """Homogeneous pixel coordinates (B, 3, H*W): rows are x, y, 1."""
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                            torch.arange(w, device=device, dtype=dtype), indexing="ij")
    grid = torch.stack([xs, ys, torch.ones_like(xs)], 0).reshape(1, 3, -1)
    return grid.expand(b, -1, -1)


def backproject(depth: torch.Tensor, inv_K: torch.Tensor) -> torch.Tensor:
    """Depth (B, 1, H, W) -> homogeneous 3-D camera points (B, 4, H*W)."""
    b, _, h, w = depth.shape
    pix = pixel_grid(b, h, w, depth.device, depth.dtype)
    cam = torch.matmul(inv_K[:, :3, :3], pix) * depth.reshape(b, 1, -1)
    ones = torch.ones((b, 1, h * w), device=depth.device, dtype=depth.dtype)
    return torch.cat([cam, ones], 1)


def project(points: torch.Tensor, K: torch.Tensor, T: torch.Tensor, h: int, w: int,
            eps: float = 1e-7) -> torch.Tensor:
    """3-D points (B, 4, N) -> grid_sample coordinates (B, H, W, 2) in [-1, 1]."""
    P = torch.matmul(K, T)[:, :3, :]
    cam = torch.matmul(P, points)
    pix = cam[:, :2, :] / (cam[:, 2:3, :] + eps)
    pix = pix.reshape(points.shape[0], 2, h, w).permute(0, 2, 3, 1)
    x = pix[..., 0] / (w - 1)
    y = pix[..., 1] / (h - 1)
    return (torch.stack([x, y], -1) - 0.5) * 2


def warp(src: torch.Tensor, depth: torch.Tensor, T: torch.Tensor, K: torch.Tensor,
         inv_K: torch.Tensor) -> torch.Tensor:
    """Synthesize the target view by sampling `src` using target depth and motion T."""
    _, _, h, w = depth.shape
    coords = project(backproject(depth, inv_K), K, T, h, w)
    return F.grid_sample(src, coords, mode="bilinear", padding_mode="border", align_corners=True)


# ----------------------------------------------------------------------------- losses
class SSIM(nn.Module):
    """Per-pixel SSIM dissimilarity, (1 - SSIM) / 2, over 3x3 windows."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(3, 1)
        self.pad = nn.ReflectionPad2d(1)
        self.C1, self.C2 = 0.01 ** 2, 0.03 ** 2

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x, y = self.pad(x), self.pad(y)
        mu_x, mu_y = self.pool(x), self.pool(y)
        sigma_x = self.pool(x * x) - mu_x ** 2
        sigma_y = self.pool(y * y) - mu_y ** 2
        sigma_xy = self.pool(x * y) - mu_x * mu_y
        n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)
        return torch.clamp((1 - n / d) / 2, 0, 1)


def photometric_error(pred: torch.Tensor, target: torch.Tensor, ssim: SSIM,
                      alpha: float = 0.85) -> torch.Tensor:
    """Per-pixel appearance error (B, 1, H, W): SSIM + L1 blend."""
    l1 = (pred - target).abs().mean(1, keepdim=True)
    return alpha * ssim(pred, target).mean(1, keepdim=True) + (1 - alpha) * l1


def smoothness_loss(disp: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """Edge-aware smoothness on mean-normalised disparity."""
    disp = disp / (disp.mean(2, True).mean(3, True) + 1e-7)
    gdx = (disp[:, :, :, :-1] - disp[:, :, :, 1:]).abs()
    gdy = (disp[:, :, :-1, :] - disp[:, :, 1:, :]).abs()
    gix = (img[:, :, :, :-1] - img[:, :, :, 1:]).abs().mean(1, keepdim=True)
    giy = (img[:, :, :-1, :] - img[:, :, 1:, :]).abs().mean(1, keepdim=True)
    return (gdx * torch.exp(-gix)).mean() + (gdy * torch.exp(-giy)).mean()
