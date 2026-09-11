"""KITTI raw helpers: calibration parsing and LiDAR -> depth map projection (NumPy only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_calib_file(path: str | Path) -> dict:
    """Parse a KITTI calibration file of `key: v1 v2 ...` lines into float arrays."""
    data = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        try:
            data[key.strip()] = np.array([float(v) for v in value.split()])
        except ValueError:          # e.g. "calib_time: 09-Jan-2012 13:57:47"
            pass
    return data


def load_velodyne_points(path: str | Path) -> np.ndarray:
    """Velodyne scan (N, 4) with homogeneous last column (reflectance replaced by 1)."""
    pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
    pts[:, 3] = 1.0
    return pts


def project_points_to_depth(points: np.ndarray, P_velo2im: np.ndarray, h: int, w: int) -> np.ndarray:
    """Project homogeneous LiDAR points (N, 4) to a sparse depth image (h, w).

    Points behind the sensor are dropped; where several points land on the
    same pixel the nearest one is kept. Pixel indices follow the KITTI devkit
    convention (rounded, then shifted by one from MATLAB's 1-based indexing).
    """
    points = points[points[:, 0] >= 0]                 # LiDAR x axis points forward
    im = points @ P_velo2im.T                           # (N, 3)
    z = im[:, 2]
    front = z > 0
    im, z = im[front], z[front]
    u = np.round(im[:, 0] / z).astype(np.int64) - 1
    v = np.round(im[:, 1] / z).astype(np.int64) - 1
    ok = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v, z = u[ok], v[ok], z[ok]
    depth = np.full(h * w, np.inf, dtype=np.float64)
    np.minimum.at(depth, v * w + u, z)                  # nearest point wins on collisions
    depth[np.isinf(depth)] = 0
    return depth.reshape(h, w).astype(np.float32)


def velo_to_depth_map(calib_dir: str | Path, velo_path: str | Path, cam: int = 2) -> np.ndarray:
    """Ground-truth sparse depth for a KITTI raw frame in rectified camera `cam`."""
    calib_dir = Path(calib_dir)
    c2c = read_calib_file(calib_dir / "calib_cam_to_cam.txt")
    v2c = read_calib_file(calib_dir / "calib_velo_to_cam.txt")
    velo2cam = np.eye(4)
    velo2cam[:3, :3] = v2c["R"].reshape(3, 3)
    velo2cam[:3, 3] = v2c["T"]
    rect = np.eye(4)
    rect[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
    P = c2c[f"P_rect_0{cam}"].reshape(3, 4)
    w, h = c2c[f"S_rect_0{cam}"].astype(int)
    return project_points_to_depth(load_velodyne_points(velo_path), P @ rect @ velo2cam, int(h), int(w))
