import numpy as np
import torch

from ml.evaluation.calibration import fit_temperature, softmax_t
from ml.evaluation.cls_metrics import classification_scores
from ml.evaluation.seg_metrics import confusion_counts, seg_scores


def test_seg_scores_known_values():
    pred = torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)
    target = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
    s = seg_scores(**confusion_counts(pred, target))
    assert s["iou"] == 1 / 3 and s["precision"] == 0.5 and s["recall"] == 0.5


def test_invalid_pixels_are_ignored():
    pred = torch.tensor([1, 1, 1], dtype=torch.bool)
    target = torch.tensor([1, 0, 0], dtype=torch.bool)
    valid = torch.tensor([1, 0, 0], dtype=torch.bool)
    assert seg_scores(**confusion_counts(pred, target, valid))["iou"] == 1.0


def test_macro_f1_perfect_predictions():
    y = np.array([0, 1, 2, 3])
    s = classification_scores(y, np.eye(4)[y], ["a", "b", "c", "d"])
    assert s["macro_f1"] == 1.0 and s["harmonic_mean_f1"] == 1.0


def test_temperature_does_not_change_predictions():
    rng = np.random.default_rng(0)
    logits, y = rng.normal(size=(200, 4)) * 5, rng.integers(0, 4, 200)
    t = fit_temperature(logits, y)
    assert t > 1.0  # over-confident random logits should be softened
    assert (softmax_t(logits, t).argmax(1) == logits.argmax(1)).all()
