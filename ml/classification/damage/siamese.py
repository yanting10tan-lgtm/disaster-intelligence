"""Siamese damage classifier: one shared encoder reads the pre and post crops, and a small
head classifies [f_pre, f_post, f_post - f_pre] into the 4 xBD damage classes."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

_BACKBONES = {
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.DEFAULT),
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.DEFAULT),
    "efficientnet_b2": (tvm.efficientnet_b2, tvm.EfficientNet_B2_Weights.DEFAULT),
}


def make_encoder(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    fn, weights = _BACKBONES[name]
    net = fn(weights=weights if pretrained else None)
    if name.startswith("resnet"):
        dim, net.fc = net.fc.in_features, nn.Identity()
    else:
        dim, net.classifier = net.classifier[-1].in_features, nn.Identity()
    return net, dim


class SiameseDamageClassifier(nn.Module):
    def __init__(self, backbone: str = "efficientnet_b2", pretrained: bool = True,
                 num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.encoder, dim = make_encoder(backbone, pretrained)
        self.head = nn.Sequential(nn.Linear(dim * 3, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                  nn.Linear(256, num_classes))

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        f_pre, f_post = self.encoder(torch.cat([pre, post], dim=0)).chunk(2, dim=0)  # same weights
        return self.head(torch.cat([f_pre, f_post, f_post - f_pre], dim=1))  # logits


def build_damage_model(model_cfg: dict, pretrained: bool | None = None) -> SiameseDamageClassifier:
    use_pre = model_cfg.get("pretrained", True) if pretrained is None else pretrained
    return SiameseDamageClassifier(model_cfg["backbone"], use_pre, model_cfg["num_classes"], model_cfg["dropout"])
