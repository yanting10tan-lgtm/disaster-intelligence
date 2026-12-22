"""Train the flood (water) model on Sen1Floods11 Sentinel-1 chips.

Run:   python -m ml.segmentation.flood.train --config ml/configs/flood_seg.yaml
Normalisation statistics come from training events only and are saved in the checkpoint.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.common.config import parse_args_and_config
from ml.common.repro import seed_everything
from ml.datasets.make_splits import select
from ml.datasets.sen1floods11 import FloodDataset, band_stats
from ml.segmentation.engine import fit


def train(cfg: dict) -> Path:
    d, tr = cfg["flood_data"], cfg["train"]
    seed_everything(cfg["seed"])
    df = pd.read_csv(d["manifest"])
    train_df, val_df = select(df, d["splits"], "train"), select(df, d["splits"], "val")
    stats = band_stats(train_df, seed=cfg["seed"])
    train_ds = FloodDataset(train_df, stats, augment=True, crop_size=tr["crop_size"])
    val_ds = FloodDataset(val_df, stats)
    return fit(cfg, train_ds, val_ds, in_channels=2,
               extra_ckpt={"task": "flood_segmentation", "band_stats": stats}, dataset_file=d["manifest"])


if __name__ == "__main__":
    train(parse_args_and_config("Train flood segmentation"))
