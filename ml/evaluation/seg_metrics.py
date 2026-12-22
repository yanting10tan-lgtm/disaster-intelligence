"""Pixel metrics for binary segmentation, from confusion counts summed over a whole split."""
from __future__ import annotations

import torch

EMPTY = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def confusion_counts(pred, target, valid=None) -> dict[str, int]:
    """Boolean tensors of the same shape. Pixels where valid is False are left out."""
    pred, target = pred.bool(), target.bool()
    if valid is not None:
        v = valid.bool()
        pred, target = pred[v], target[v]
    return {"tp": int((pred & target).sum()), "fp": int((pred & ~target).sum()),
            "fn": int((~pred & target).sum()), "tn": int((~pred & ~target).sum())}


def add_counts(total: dict, c: dict) -> None:
    for k in EMPTY:
        total[k] += c[k]


def _div(a, b, empty):
    return a / b if b > 0 else empty


def seg_scores(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision, recall = _div(tp, tp + fp, 0.0), _div(tp, tp + fn, 0.0)
    return {"iou": _div(tp, tp + fp + fn, 1.0), "dice": _div(2 * tp, 2 * tp + fp + fn, 1.0),
            "precision": precision, "recall": recall,
            "f1": _div(2 * precision * recall, precision + recall, 0.0),
            "fpr": _div(fp, fp + tn, 0.0)}
