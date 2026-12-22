"""Pre/post crops around each labelled building, with its damage class."""
from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.datasets.make_splits import select
from ml.datasets.transforms import color_jitter, random_flip_rot, to_tensor_image
from ml.preprocessing.tiling import read_rgb


class DamageCropDataset(Dataset):
    def __init__(self, crops_csv: str | pd.DataFrame, splits: dict | None, split: str | None, augment: bool = False):
        df = crops_csv if isinstance(crops_csv, pd.DataFrame) else pd.read_csv(crops_csv)
        self.df = select(df, splits, split) if splits is not None else df.reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No crops for split {split!r}")
        self.augment = augment

    @property
    def labels(self) -> list[int]:
        return self.df["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        rec = self.df.iloc[i]
        pre, post = read_rgb(rec["pre"]), read_rgb(rec["post"])
        if self.augment:
            pre, post = random_flip_rot([pre, post])            # same geometry for both dates
            pre, post = color_jitter(pre), color_jitter(post)    # different lighting per date
        return to_tensor_image(pre), to_tensor_image(post), torch.tensor(int(rec["label"]))
