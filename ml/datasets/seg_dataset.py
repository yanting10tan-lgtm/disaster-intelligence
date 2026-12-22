"""Building segmentation tiles (pre-disaster image + footprint mask)."""
from __future__ import annotations

import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.datasets.make_splits import select
from ml.datasets.transforms import color_jitter, random_crop, random_flip_rot, to_tensor_image
from ml.preprocessing.tiling import read_rgb


class BuildingSegDataset(Dataset):
    def __init__(self, tiles_csv: str, splits: dict, split: str, augment: bool = False,
                 crop_size: int | None = None, image_source: str = "pre"):
        df = select(pd.read_csv(tiles_csv), splits, split)
        if df.empty:
            raise ValueError(f"No tiles for split {split!r}")
        self.images, self.masks, self.events = df[image_source].tolist(), df["mask"].tolist(), df["event"].tolist()
        self.augment, self.crop_size = augment, crop_size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        img = read_rgb(self.images[i])
        mask = cv2.imread(self.masks[i], cv2.IMREAD_GRAYSCALE)
        if self.augment:
            if self.crop_size:
                img, mask = random_crop([img, mask], self.crop_size)
            img, mask = random_flip_rot([img, mask])
            img = color_jitter(img)
        target = torch.from_numpy((mask > 0).astype("float32"))[None]
        return to_tensor_image(img), target, torch.ones_like(target)  # (x, target, valid)
