"""BCE + Dice for segmentation (with a mask so flood no-data pixels are ignored)
   and focal loss for the imbalanced damage classes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedBCEDiceLoss(nn.Module):
    """0.5 * BCE + 0.5 * soft Dice. Pixels where valid == 0 are ignored.

    Sen1Floods11 mark no-data pixels with -1; they must not count as "not water".

    With valid=None every pixel counts (building segmentation).
    """

    def __init__(self, bce_weight: float = 0.5, eps: float = 1.0):
        super().__init__()
        self.w, self.eps = bce_weight, eps

    def forward(self, logits, target, valid=None):
        if valid is None:
            valid = torch.ones_like(target)
        prob = torch.sigmoid(logits) * valid
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * valid).sum() / valid.sum().clamp_min(1.0)
        t = target * valid
        inter = (prob * t).sum(dim=(1, 2, 3))
        denom = prob.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3))
        dice = 1 - (2 * inter + self.eps) / (denom + self.eps)
        return self.w * bce + (1 - self.w) * dice.mean()


class FocalLoss(nn.Module):
    """Multiclass Focal Loss (Lin et al., 2017). It down-weights easy example so the rare
        minor and major damage classes get more of the gradient."""

    def __init__(self, gamma: float = 2.0, weight=None, label_smoothing: float=0.0):
        super().__init__()
        self.gamma, self.label_smoothing = gamma, label_smoothing
        self.register_buffer("weight", weight)

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1).clamp_min(1e-8)
        return ((1 - pt) ** self.gamma * ce).mean()



def build_cls_loss(name: str, weight=None, label_smoothing: float=0.0, gamma: float=2.0) -> nn.Module:
    if name == "ce":
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma, weight, label_smoothing)
    raise ValueError(f"Unknown loss {name!r} (ce | focal)")
