import numpy as np
from PIL import Image

from depth.splits import build_splits, training_frames


def _make_drive(root, name, n, static=(), velo=False):
    d = root / "2011_09_26" / name
    (d / "image_02" / "data").mkdir(parents=True)
    rng = np.random.default_rng(len(name))
    frame = rng.integers(0, 255, (40, 128), dtype=np.uint8)
    for i in range(n):
        if i not in static:
            frame = np.roll(frame, 7, axis=1)            # camera moving
        Image.fromarray(frame).save(d / "image_02" / "data" / f"{i:010d}.png")
        if velo:
            (d / "velodyne_points" / "data").mkdir(parents=True, exist_ok=True)
            np.zeros((4, 4), np.float32).tofile(d / "velodyne_points" / "data" / f"{i:010d}.bin")
    return d


def test_static_frames_and_edges_are_dropped(tmp_path):
    d = _make_drive(tmp_path, "2011_09_26_drive_0001_sync", 12, static={5, 6, 7})
    keep = training_frames(d)
    assert 0 not in keep and 11 not in keep       # need both neighbours
    assert 6 not in keep                           # stationary
    assert 2 in keep and 9 in keep


def test_test_drives_are_held_out(tmp_path):
    _make_drive(tmp_path, "2011_09_26_drive_0001_sync", 30)
    _make_drive(tmp_path, "2011_09_26_drive_0002_sync", 30, velo=True)
    s = build_splits(tmp_path, ["drive_0002"], test_every=5)
    assert all("drive_0002" in l for l in s["test"]) and len(s["test"]) == 6
    assert not any("drive_0002" in l for l in s["train"] + s["val"])
    assert s["val"] and s["train"]
