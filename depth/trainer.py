"""Self-supervised training: depth + pose networks learn from view synthesis alone.

Loss per scale s (disparity upsampled to full resolution):
  per-pixel minimum reprojection error over the previous and next frames,
  with auto-masking (pixels where the *un-warped* source already matches the
  target are ignored: static camera, objects moving with the camera), plus
  edge-aware smoothness weighted by 1e-3 / 2**s.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .datasets import KITTIRawDataset, read_split
from .layers import SSIM, disp_to_depth, photometric_error, smoothness_loss, transformation_from_parameters, warp
from .networks import DepthModel, PoseModel


@dataclass
class Config:
    data_root: str = "data/kitti"
    split_dir: str = "splits"
    out_dir: str = "runs/default"
    height: int = 192
    width: int = 640
    batch_size: int = 12
    epochs: int = 20
    lr: float = 1e-4
    lr_step: int = 15
    num_layers: int = 18
    pretrained: bool = True
    workers: int = 4
    min_depth: float = 0.1
    max_depth: float = 100.0
    smooth_weight: float = 1e-3
    scales: tuple = (0, 1, 2, 3)
    log_every: int = 200
    wandb: bool = False
    wandb_project: str = "monocular-depth-estimation"
    max_steps: Optional[int] = None      # stop early (smoke tests)
    seed: int = 0


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


class Trainer:
    def __init__(self, cfg: Config, device: Optional[torch.device] = None):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.device = device or pick_device()
        self.depth = DepthModel(cfg.num_layers, cfg.pretrained).to(self.device)
        self.pose = PoseModel(cfg.num_layers, cfg.pretrained).to(self.device)
        params = list(self.depth.parameters()) + list(self.pose.parameters())
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.sched = torch.optim.lr_scheduler.StepLR(self.opt, cfg.lr_step, 0.1)
        self.ssim = SSIM().to(self.device)
        self.epoch, self.step, self.best_val = 0, 0, float("inf")
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.run = None

    # ------------------------------------------------------------------ loss
    def compute_losses(self, inputs: dict):
        cfg = self.cfg
        target = inputs[("color", 0, 0)]
        h, w = target.shape[-2:]
        outputs = self.depth(inputs[("color_aug", 0, 0)])

        poses = {}
        for f in (-1, 1):
            a, b = (inputs[("color_aug", f, 0)], inputs[("color_aug", 0, 0)]) if f < 0 else \
                   (inputs[("color_aug", 0, 0)], inputs[("color_aug", f, 0)])
            axisangle, translation = self.pose(a, b)
            poses[f] = transformation_from_parameters(axisangle, translation, invert=(f < 0))

        K, inv_K = inputs[("K", 0)], inputs[("inv_K", 0)]
        identity = torch.cat([photometric_error(inputs[("color", f, 0)], target, self.ssim)
                              for f in (-1, 1)], 1)
        identity = identity + torch.randn_like(identity) * 1e-5     # break ties

        total, parts = 0.0, {}
        for s in cfg.scales:
            disp = outputs[("disp", s)]
            disp_full = F.interpolate(disp, [h, w], mode="bilinear", align_corners=False)
            _, depth = disp_to_depth(disp_full, cfg.min_depth, cfg.max_depth)
            reproj = []
            for f in (-1, 1):
                warped = warp(inputs[("color", f, 0)], depth, poses[f], K, inv_K)
                reproj.append(photometric_error(warped, target, self.ssim))
                if s == 0:
                    outputs[("warped", f)] = warped
            reproj = torch.cat(reproj, 1)
            best, which = torch.cat([identity, reproj], 1).min(1, keepdim=True)
            if s == 0:
                outputs["automask"] = (which >= identity.shape[1]).float()
            smooth = smoothness_loss(disp, inputs[("color", 0, s)])
            loss_s = best.mean() + cfg.smooth_weight * smooth / (2 ** s)
            parts[f"loss/scale{s}"] = float(loss_s.detach())
            total = total + loss_s
        total = total / len(cfg.scales)
        return total, outputs, parts

    # ------------------------------------------------------------------ loops
    def loaders(self):
        c = self.cfg
        split = Path(c.split_dir)
        train = KITTIRawDataset(c.data_root, read_split(split / "train.txt"), c.height, c.width, is_train=True)
        val = KITTIRawDataset(c.data_root, read_split(split / "val.txt"), c.height, c.width, is_train=False)
        pin = self.device.type == "cuda"
        return (DataLoader(train, c.batch_size, shuffle=True, num_workers=c.workers, pin_memory=pin, drop_last=True),
                DataLoader(val, c.batch_size, shuffle=False, num_workers=c.workers, pin_memory=pin))

    def train_epoch(self, loader) -> float:
        self.depth.train(); self.pose.train()
        running, n, t0 = 0.0, 0, time.time()
        for batch in loader:
            batch = to_device(batch, self.device)
            loss, outputs, parts = self.compute_losses(batch)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            running += float(loss.detach()); n += 1; self.step += 1
            if self.step % self.cfg.log_every == 0:
                rate = n / (time.time() - t0)
                print(f"epoch {self.epoch} step {self.step} loss {running / n:.4f} ({rate:.2f} it/s)", flush=True)
                self.log({"train/loss": running / n, "lr": self.opt.param_groups[0]["lr"], **parts},
                         images=(batch, outputs))
            if self.cfg.max_steps and self.step >= self.cfg.max_steps:
                break
        return running / max(n, 1)

    @torch.no_grad()
    def validate(self, loader) -> float:
        self.depth.eval(); self.pose.eval()
        total, n = 0.0, 0
        for batch in loader:
            loss, _, _ = self.compute_losses(to_device(batch, self.device))
            total += float(loss); n += 1
            if self.cfg.max_steps and n >= 5:
                break
        return total / max(n, 1)

    def fit(self, resume: Optional[str] = None) -> dict:
        if resume:
            self.load(resume)
        train_loader, val_loader = self.loaders()
        print(f"device={self.device} train={len(train_loader.dataset)} val={len(val_loader.dataset)} frames")
        if self.cfg.wandb:
            import wandb
            self.run = wandb.init(project=self.cfg.wandb_project, config=asdict(self.cfg), resume="allow")
        history = []
        while self.epoch < self.cfg.epochs:
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            self.sched.step()
            history.append({"epoch": self.epoch, "train_loss": train_loss, "val_loss": val_loss})
            print(f"epoch {self.epoch} done: train {train_loss:.4f} val {val_loss:.4f}", flush=True)
            self.log({"train/epoch_loss": train_loss, "val/loss": val_loss, "epoch": self.epoch})
            self.epoch += 1
            self.save(self.out / "last.pt")
            if val_loss < self.best_val:
                self.best_val = val_loss
                self.save(self.out / "best.pt")
            (self.out / "history.json").write_text(json.dumps(history, indent=2))
            if self.cfg.max_steps and self.step >= self.cfg.max_steps:
                break
        if self.run:
            self.run.finish()
        return {"history": history, "best_val": self.best_val}

    # ------------------------------------------------------------------ io
    def save(self, path: Path) -> None:
        torch.save({"depth": self.depth.state_dict(), "pose": self.pose.state_dict(),
                    "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                    "epoch": self.epoch, "step": self.step, "best_val": self.best_val,
                    "config": asdict(self.cfg)}, path)

    def load(self, path: str) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.depth.load_state_dict(ck["depth"]); self.pose.load_state_dict(ck["pose"])
        self.opt.load_state_dict(ck["opt"]); self.sched.load_state_dict(ck["sched"])
        self.epoch, self.step, self.best_val = ck["epoch"], ck["step"], ck["best_val"]
        print(f"resumed from {path} at epoch {self.epoch}")

    def log(self, metrics: dict, images=None) -> None:
        if not self.run:
            return
        payload = dict(metrics)
        if images is not None:
            import wandb
            from .visualize import colorize
            batch, outputs = images
            disp = outputs[("disp", 0)][0, 0].detach().float().cpu().numpy()
            img = (batch[("color", 0, 0)][0].permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
            payload["samples/image"] = wandb.Image(img)
            payload["samples/disparity"] = wandb.Image(colorize(disp))
            payload["samples/automask"] = wandb.Image(outputs["automask"][0, 0].cpu().numpy())
        self.run.log(payload, step=self.step)


def load_depth_model(checkpoint: str, device=None) -> tuple:
    """Load only the depth network from a training checkpoint for inference."""
    device = device or pick_device()
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck.get("config", {})
    model = DepthModel(cfg.get("num_layers", 18), pretrained=False).to(device)
    model.load_state_dict(ck["depth"])
    model.eval()
    return model, cfg, device
