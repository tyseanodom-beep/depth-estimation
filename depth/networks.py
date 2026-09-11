"""Depth and pose networks: ResNet encoder + U-Net style disparity decoder."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

_RESNETS = {
    18: (models.resnet18, "ResNet18_Weights", [64, 64, 128, 256, 512]),
    50: (models.resnet50, "ResNet50_Weights", [64, 256, 512, 1024, 2048]),
}


class ResnetEncoder(nn.Module):
    """ResNet feature pyramid. `num_input_images=2` stacks two frames for the pose net."""

    def __init__(self, num_layers: int = 18, pretrained: bool = True, num_input_images: int = 1):
        super().__init__()
        ctor, weights_name, chans = _RESNETS[num_layers]
        weights = getattr(models, weights_name).IMAGENET1K_V1 if pretrained else None
        net = ctor(weights=weights)
        if num_input_images > 1:
            w = net.conv1.weight.data
            conv = nn.Conv2d(3 * num_input_images, 64, 7, 2, 3, bias=False)
            # replicate ImageNet filters across the stacked frames, keep activation scale
            conv.weight.data = torch.cat([w] * num_input_images, 1) / num_input_images
            net.conv1 = conv
        net.fc = nn.Identity()
        self.net = net
        self.num_ch_enc = chans

    def forward(self, x: torch.Tensor) -> list:
        x = (x - 0.45) / 0.225
        n = self.net
        f0 = n.relu(n.bn1(n.conv1(x)))          # 1/2
        f1 = n.layer1(n.maxpool(f0))            # 1/4
        f2 = n.layer2(f1)                       # 1/8
        f3 = n.layer3(f2)                       # 1/16
        f4 = n.layer4(f3)                       # 1/32
        return [f0, f1, f2, f3, f4]


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(cin, cout, 3)
        self.act = nn.ELU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(self.pad(x)))


class DepthDecoder(nn.Module):
    """Upsampling decoder with skip connections; sigmoid disparity at 4 scales.

    Output ("disp", s) has resolution input / 2**s.
    """

    def __init__(self, num_ch_enc: list, scales=(0, 1, 2, 3)):
        super().__init__()
        self.scales = tuple(scales)
        dec = [16, 32, 64, 128, 256]
        self.up0 = nn.ModuleList()
        self.up1 = nn.ModuleList()
        for i in range(5):                      # index i handles pyramid level i
            cin = num_ch_enc[-1] if i == 4 else dec[i + 1]
            self.up0.append(ConvBlock(cin, dec[i]))
            skip = num_ch_enc[i - 1] if i > 0 else 0
            self.up1.append(ConvBlock(dec[i] + skip, dec[i]))
        self.dispconv = nn.ModuleDict({
            str(s): nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dec[s], 1, 3)) for s in self.scales})

    def forward(self, feats: list) -> dict:
        out = {}
        x = feats[-1]
        for i in range(4, -1, -1):
            x = self.up0[i](x)
            x = [F.interpolate(x, scale_factor=2, mode="nearest")]
            if i > 0:
                x.append(feats[i - 1])
            x = self.up1[i](torch.cat(x, 1))
            if i in self.scales:
                out[("disp", i)] = torch.sigmoid(self.dispconv[str(i)](x))
        return out


class PoseDecoder(nn.Module):
    """Predicts 6-DoF relative motion (axis-angle + translation) between two frames."""

    def __init__(self, num_ch_enc: list):
        super().__init__()
        self.squeeze = nn.Conv2d(num_ch_enc[-1], 256, 1)
        self.conv1 = nn.Conv2d(256, 256, 3, 1, 1)
        self.conv2 = nn.Conv2d(256, 256, 3, 1, 1)
        self.out = nn.Conv2d(256, 6, 1)

    def forward(self, feats: list):
        x = F.relu(self.squeeze(feats[-1]))
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.out(x).mean(3).mean(2)          # global average -> (B, 6)
        x = 0.01 * x.reshape(-1, 1, 6)           # small initial motions train more stably
        return x[..., :3], x[..., 3:]           # axisangle (B,1,3), translation (B,1,3)


class DepthModel(nn.Module):
    """Image (B,3,H,W) in [0,1] -> {("disp", s): sigmoid disparity}."""

    def __init__(self, num_layers: int = 18, pretrained: bool = True):
        super().__init__()
        self.encoder = ResnetEncoder(num_layers, pretrained)
        self.decoder = DepthDecoder(self.encoder.num_ch_enc)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class PoseModel(nn.Module):
    """Two frames in temporal order -> (axisangle, translation)."""

    def __init__(self, num_layers: int = 18, pretrained: bool = True):
        super().__init__()
        self.encoder = ResnetEncoder(num_layers, pretrained, num_input_images=2)
        self.decoder = PoseDecoder(self.encoder.num_ch_enc)

    def forward(self, a, b):
        return self.decoder(self.encoder(torch.cat([a, b], 1)))
