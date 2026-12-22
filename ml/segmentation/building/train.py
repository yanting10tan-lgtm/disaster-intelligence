"""Train the building footprint model (ResNet34 U-Net on pre-disaster tiles).

Run:   python -m ml.segmentation.building.train --config ml/configs/building_seg.yaml
Quick smoke test: add  --set train.epochs=1 train.max_batches_per_epoch=5
"""
from __future__ import annotations

from pathlib import Path

from ml.common.config import parse_args_and_config
from ml.common.repro import seed_everything
from ml.datasets.seg_dataset import BuildingSegDataset
from ml.segmentation.engine import fit


def train(cfg: dict) -> Path:
    data, tr = cfg["data"], cfg["train"]
    seed_everything(data["seed"])
    tiles_csv = str(Path(data["paths"]["manifests_dir"]) / "seg_tiles.csv")
    train_ds = BuildingSegDataset(tiles_csv, data["splits"], "train", augment=True, crop_size=tr["crop_size"])
    val_ds = BuildingSegDataset(tiles_csv, data["splits"], "val")
    return fit(cfg, train_ds, val_ds, in_channels=3, extra_ckpt={"task": "building_segmentation"},
               dataset_file=tiles_csv)


if __name__ == "__main__":
    train(parse_args_and_config("Train building segmentation"))
