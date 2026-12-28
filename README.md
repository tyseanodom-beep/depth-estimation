# Self-Supervised Monocular Depth Estimation

Predicts a dense depth map from a **single camera image**, trained on driving video with
**no depth labels**. The network learns depth by predicting how each frame should look from the
neighbouring frames' viewpoints; if the predicted depth and camera motion are right, the warped
neighbour matches the real frame.

![Input frame (top) and predicted depth (bottom, brighter = closer) on a held-out KITTI drive](results/samples/0000.png)

*Top: input frame from a held-out KITTI drive. Bottom: predicted disparity (brighter = closer).*

## How it works

```
frames t-1, t, t+1 ──► PoseNet (ResNet18) ──► camera motion t→t-1, t→t+1
frame t ─────────────► DepthNet (ResNet18 encoder + U-Net decoder) ──► disparity at 4 scales
                                   │
          back-project pixels with depth, move them with the predicted motion,
          re-project into the neighbour frame and sample it (differentiable warping)
                                   │
          loss = min over neighbours of (0.85·SSIM + 0.15·L1)   ← per-pixel minimum reprojection
               + auto-masking of pixels that don't move (static camera, cars moving with us)
               + 1e-3 · edge-aware disparity smoothness
```

Key details:
- **Per-pixel minimum reprojection** handles occlusions: a pixel hidden in the previous frame is usually visible in the next.
- **Auto-masking** ignores pixels where the un-warped neighbour already matches, which would otherwise teach the network "infinite depth".
- **Multi-scale loss at full resolution**: low-resolution disparities are upsampled before warping, which avoids texture-copy artefacts.
- **Static-frame filtering**: frames where the car is stopped are removed from training (no parallax, nothing to learn).
- **Evaluation** against projected LiDAR on **held-out drives**: Garg crop, 80 m cap, per-image median scaling (monocular depth is only known up to scale).

The method follows **Monodepth2** (Godard, Mac Aodha, Firman, Brostow, *Digging Into Self-Supervised
Monocular Depth Estimation*, ICCV 2019). This repository is an independent implementation of that
approach written for this project; no code is copied from the original repository.

## Results

Trained on a subset of KITTI raw and evaluated on 224 frames from held-out drives ([`results/metrics.md`](results/metrics.md),
[`results/metrics.json`](results/metrics.json)); `scripts/evaluate.py` regenerates them.
Numbers are **not directly comparable** to the official Eigen benchmark, which uses the full
training set and a fixed 697-frame test list.

| abs rel | sq rel | RMSE | RMSE log | δ<1.25 | δ<1.25² | δ<1.25³ |
|---------|--------|-------|----------|--------|---------|---------|
| 0.167   | 1.478  | 6.666 | 0.245    | 0.767  | 0.933   | 0.974   |

ResNet18 encoder, 20 epochs, batch size 12, LR step at 15, single T4 GPU.


## Run it

The easiest path is Google Colab with a free T4 GPU: open `notebooks/train_colab.ipynb`.

Locally (CUDA, Apple Silicon `mps`, or CPU):

```bash
pip install -r requirements.txt
python -m pytest -q                                            # 16 tests: geometry, metrics, data, one training step
python scripts/download_kitti.py --preset small --out data/kitti   # ~8 training + 4 test drives
python scripts/make_splits.py --data data/kitti --preset small
python scripts/train.py --data data/kitti --out runs/run1 --epochs 20 --wandb
python scripts/evaluate.py --data data/kitti --checkpoint runs/run1/best.pt
python scripts/predict.py --checkpoint runs/run1/best.pt my_photo.jpg
```

Resume an interrupted run with `--resume runs/run1/last.pt`.

## Project layout

```
depth/
  networks.py     ResNet encoder, disparity decoder, pose network
  layers.py       back-projection, projection, warping, SSIM, smoothness, pose maths
  trainer.py      losses, training/validation loops, checkpoints, W&B logging
  datasets.py     KITTI raw loader: target + neighbours, multi-scale, colour/flip augmentation
  splits.py       drive-level held-out test split, static-frame filtering
  kitti_utils.py  calibration parsing, LiDAR -> sparse depth projection
  metrics.py      abs rel, sq rel, RMSE, RMSE log, δ thresholds
scripts/          download_kitti, make_splits, train, evaluate, predict
tests/            unit tests (NumPy tests run anywhere; PyTorch tests run where torch is installed)
notebooks/        Colab notebook
```

## Data

KITTI raw © Geiger, Lenz, Stiller and Urtasun, licensed CC BY-NC-SA 3.0 for non-commercial use.
Data is downloaded by the script and is not stored in this repository.

## License

MIT for the code in this repository.
