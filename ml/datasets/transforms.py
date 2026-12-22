"""Augmentations that apply the same geometry to every array in a group (image, mask, ...).

Satellite images have no fixed "up", so flips and 90-degree rotations are realistic.
"""
from __future__ import annotations

import random

import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def random_flip_rot(arrays: list[np.ndarray]) -> list[np.ndarray]:
    k = random.randint(0, 3)
    hflip, vflip = random.random() < 0.5, random.random() < 0.5
    out = []
    for a in arrays:
        a = np.rot90(a, k, axes=(0, 1))
        if hflip:
            a = a[:, ::-1]
        if vflip:
            a = a[::-1, :]
        out.append(np.ascontiguousarray(a))
    return out


def random_crop(arrays: list[np.ndarray], size: int) -> list[np.ndarray]:
    h, w = arrays[0].shape[:2]
    if h <= size and w <= size:
        return arrays
    r, c = random.randint(0, max(h - size, 0)), random.randint(0, max(w - size, 0))
    return [a[r:r + size, c:c + size] for a in arrays]


def color_jitter(img: np.ndarray, brightness: float = 0.15, contrast: float = 0.15) -> np.ndarray:
    """Mild brightness and contrast change on a uint8 RGB image (haze, sun angle)."""
    x = img.astype(np.float32)
    b = 1.0 + random.uniform(-brightness, brightness)
    c = 1.0 + random.uniform(-contrast, contrast)
    mean = x.mean()
    return np.clip((x - mean) * c + mean * b, 0, 255).astype(np.uint8)


def to_tensor_image(img: np.ndarray) -> torch.Tensor:
    """uint8 HWC RGB -> ImageNet-normalised float CHW tensor."""
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())
