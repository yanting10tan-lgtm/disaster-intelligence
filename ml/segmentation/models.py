"""U-Net decoder on an ImageNet-pretrained ResNet encoder. Used for buildings (3 RGB bands)
and floods (2 radar bands). Input (N, C, H, W) -> logits (N, 1, H, W)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

_RESNETS = {
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.DEFAULT),
    "resnet34": (tvm.resnet34, tvm.ResNet34_Weights.DEFAULT),
}
_CHANNELS = [64, 64, 128, 256, 512]  # stem, layer1..layer4 for resnet18/34


def adapt_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """For inputs that are not RGB (radar has 2 bands): average the pretrained RGB filters."""
    if in_channels == conv.in_channels:
        return conv
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    with torch.no_grad():
        new.weight.copy_(conv.weight.mean(dim=1, keepdim=True).repeat(1, in_channels, 1, 1) * 3.0 / in_channels)
    return new


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetUNet(nn.Module):
    def __init__(self, encoder: str = "resnet34", pretrained: bool = True, in_channels: int = 3,
                 decoder=(256, 128, 64, 32, 16)):
        super().__init__()
        fn, weights = _RESNETS[encoder]
        net = fn(weights=weights if pretrained else None)
        net.conv1 = adapt_first_conv(net.conv1, in_channels)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)  # 1/2
        self.pool = net.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        c, d = _CHANNELS, decoder
        self.dec4 = DecoderBlock(c[4], c[3], d[0])
        self.dec3 = DecoderBlock(d[0], c[2], d[1])
        self.dec2 = DecoderBlock(d[1], c[1], d[2])
        self.dec1 = DecoderBlock(d[2], c[0], d[3])
        self.dec0 = DecoderBlock(d[3], 0, d[4])
        self.head = nn.Conv2d(d[4], 1, 1)

    def forward(self, x):
        size = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        y = self.dec0(self.dec1(self.dec2(self.dec3(self.dec4(s4, s3), s2), s1), s0))
        if y.shape[-2:] != size:
            y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
        return self.head(y)


def build_seg_model(model_cfg: dict, in_channels: int, pretrained: bool | None = None) -> ResNetUNet:
    """pretrained=False is used when loading a checkpoint (its weights replace ImageNet's)."""
    use_pre = model_cfg.get("pretrained", True) if pretrained is None else pretrained
    return ResNetUNet(model_cfg.get("encoder", "resnet34"), use_pre, in_channels)
