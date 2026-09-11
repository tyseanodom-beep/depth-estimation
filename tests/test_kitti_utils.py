import numpy as np

from depth.kitti_utils import project_points_to_depth, read_calib_file, velo_to_depth_map


def _write_calib(d):
    (d / "calib_cam_to_cam.txt").write_text(
        "calib_time: 09-Jan-2012 13:57:47\n"
        "S_rect_02: 1.000000e+02 5.000000e+01\n"
        "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
        "P_rect_02: 50 0 50 0 0 50 25 0 0 0 1 0\n")
    # velodyne frame: x forward, y left, z up  ->  camera: x right, y down, z forward
    (d / "calib_velo_to_cam.txt").write_text(
        "calib_time: 15-Mar-2012 11:37:16\nR: 0 -1 0 0 0 -1 1 0 0\nT: 0 0 0\n")


def test_read_calib_skips_text_values(tmp_path):
    _write_calib(tmp_path)
    c = read_calib_file(tmp_path / "calib_cam_to_cam.txt")
    assert "calib_time" not in c and c["P_rect_02"].shape == (12,)


def test_point_straight_ahead_lands_near_principal_point(tmp_path):
    _write_calib(tmp_path)
    pts = np.array([[10.0, 0.0, 0.0, 1.0],     # 10 m ahead
                    [-5.0, 0.0, 0.0, 1.0]],    # behind the car: dropped
                   dtype=np.float32)
    pts.tofile(tmp_path / "scan.bin")
    depth = velo_to_depth_map(tmp_path, tmp_path / "scan.bin")
    assert depth.shape == (50, 100)
    assert np.count_nonzero(depth) == 1
    v, u = np.argwhere(depth > 0)[0]
    assert (u, v) == (49, 24)                   # principal point (50, 25) minus devkit's 1-px shift
    assert np.isclose(depth[v, u], 10.0)


def test_nearest_point_wins_on_collision():
    P = np.array([[50, 0, 50, 0], [0, 50, 25, 0], [0, 0, 1, 0]], dtype=np.float64)
    # identity extrinsics; two points on the same ray (x/z = 0.1) at 20 m and 5 m
    pts = np.array([[2.0, 0, 20, 1], [0.5, 0, 5, 1]], dtype=np.float64)
    depth = project_points_to_depth(pts, P, 50, 100)
    assert np.count_nonzero(depth) == 1
    assert np.isclose(depth.max(), 5.0)
