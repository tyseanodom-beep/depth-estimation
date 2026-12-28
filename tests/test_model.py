"""PyTorch tests (skipped where torch isn't installed). Run these first in Colab."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from depth.datasets import KITTIRawDataset  # noqa: E402
from depth.layers import SSIM, rot_from_axisangle, transformation_from_parameters, warp  # noqa: E402
from depth.networks import DepthModel, PoseModel  # noqa: E402
from depth.trainer import Config, Trainer  # noqa: E402


def _K(b, h, w):
    K = torch.tensor([[0.58 * w, 0, 0.5 * w, 0], [0, 1.92 * h, 0.5 * h, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
    K = K.repeat(b, 1, 1)
    return K, torch.linalg.inv(K)


def test_identity_motion_reproduces_the_image():
    img = torch.rand(2, 3, 32, 96)
    depth = torch.rand(2, 1, 32, 96) * 50 + 1
    K, inv_K = _K(2, 32, 96)
    out = warp(img, depth, torch.eye(4).repeat(2, 1, 1), K, inv_K)
    assert torch.allclose(out, img, atol=1e-4)


def test_rotation_is_orthonormal_and_matches_90_degrees_about_z():
    R = rot_from_axisangle(torch.tensor([[[0, 0, np.pi / 2]]], dtype=torch.float32))[0, :3, :3]
    assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-6)
    assert torch.allclose(R @ torch.tensor([1., 0, 0]), torch.tensor([0., 1, 0]), atol=1e-6)


def test_inverted_transform_is_the_inverse():
    aa, t = torch.tensor([[[0.1, -0.2, 0.05]]]), torch.tensor([[[0.5, 0.1, -1.0]]])
    T = transformation_from_parameters(aa, t)
    Ti = transformation_from_parameters(aa, t, invert=True)
    assert torch.allclose(Ti @ T, torch.eye(4), atol=1e-5)


def test_ssim_of_identical_images_is_zero():
    x = torch.rand(1, 3, 20, 20)
    assert SSIM()(x, x).max() < 1e-4


def test_output_shapes():
    d = DepthModel(18, pretrained=False)
    out = d(torch.rand(2, 3, 192, 640))
    for s in range(4):
        assert out[("disp", s)].shape == (2, 1, 192 // 2 ** s, 640 // 2 ** s)
        assert out[("disp", s)].min() >= 0 and out[("disp", s)].max() <= 1
    aa, t = PoseModel(18, pretrained=False)(torch.rand(2, 3, 192, 640), torch.rand(2, 3, 192, 640))
    assert aa.shape == (2, 1, 3) and t.shape == (2, 1, 3)


def _fake_kitti(root, n=6, h=96, w=320):
    d = root / "2011_09_26" / "2011_09_26_drive_0001_sync" / "image_02" / "data"
    d.mkdir(parents=True)
    from PIL import Image
    base = np.random.default_rng(0).integers(0, 255, (h, w + 40, 3), dtype=np.uint8)
    for i in range(n):
        Image.fromarray(base[:, i * 4:i * 4 + w]).save(d / f"{i:010d}.png")
    return [f"2011_09_26/2011_09_26_drive_0001_sync {i} l" for i in range(1, n - 1)]


def test_dataset_items_and_one_training_step(tmp_path):
    lines = _fake_kitti(tmp_path)
    ds = KITTIRawDataset(tmp_path, lines, height=64, width=192, is_train=True)
    item = ds[0]
    assert item[("color", 0, 0)].shape == (3, 64, 192)
    assert item[("color", 0, 3)].shape == (3, 8, 24)
    assert item[("color", -1, 0)].shape == (3, 64, 192)
    assert torch.allclose(item[("K", 0)] @ item[("inv_K", 0)], torch.eye(4), atol=1e-4)

    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    tr = Trainer(Config(pretrained=False, out_dir=str(tmp_path / "run"), height=64, width=192),
                 device=torch.device("cpu"))
    losses = []
    for _ in range(3):
        loss, outputs, parts = tr.compute_losses(batch)
        tr.opt.zero_grad(); loss.backward(); tr.opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses))
    assert outputs["automask"].shape == (2, 1, 64, 192)
    tr.save(tmp_path / "ck.pt")
    from depth.trainer import load_depth_model
    model, cfg, _ = load_depth_model(str(tmp_path / "ck.pt"), device=torch.device("cpu"))
    assert cfg["height"] == 64
