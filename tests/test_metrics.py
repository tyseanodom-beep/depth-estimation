import numpy as np

from depth.metrics import compute_errors, evaluate_frame, garg_crop, markdown_table


def test_perfect_prediction_has_zero_error():
    gt = np.linspace(2, 60, 500)
    e = compute_errors(gt, gt.copy())
    assert e["abs_rel"] == 0 and e["rmse"] == 0 and e["a1"] == 1.0


def test_known_values():
    gt = np.array([10.0, 10.0])
    pred = np.array([12.0, 8.0])
    e = compute_errors(gt, pred)
    assert np.isclose(e["abs_rel"], 0.2)
    assert np.isclose(e["rmse"], 2.0)
    assert e["a1"] == 0.5            # 12/10 = 1.2 passes; 10/8 = 1.25 is not < 1.25


def test_median_scaling_removes_global_scale():
    h, w = 60, 200
    gt = np.zeros((h, w), np.float32)
    rng = np.random.default_rng(0)
    ys, xs = rng.integers(30, 58, 400), rng.integers(10, 190, 400)
    gt[ys, xs] = rng.uniform(3, 70, 400)
    true_depth = np.where(gt > 0, gt, 10.0)
    pred_disp = 1.0 / (true_depth * 3.7)            # right shape, wrong scale
    errors, ratio = evaluate_frame(gt, pred_disp)
    assert np.isclose(ratio, 1 / 3.7, rtol=1e-3)   # prediction was 3.7x too far
    assert errors["abs_rel"] < 1e-3 and errors["a1"] == 1.0


def test_garg_crop_covers_lower_centre():
    m = garg_crop(375, 1242)
    assert not m[0].any() and m[300, 600] and not m[300, 5]


def test_markdown_table_has_all_columns():
    t = markdown_table({k: 0.1 for k in ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]})
    assert t.count("|") == 3 * 8
