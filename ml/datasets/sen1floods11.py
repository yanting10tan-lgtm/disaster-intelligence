"""Sen1Floods11 hand-labelled chips: manifest, normalisation and Dataset.

Chips are named EVENT_CHIPID_LAYER.tif, for example Bolivia_103757_S1Hand.tif. Layers used:
  S1Hand        Sentinel-1 radar, 2 bands (VV, VH) in dB, may contain NaN
  LabelHand     -1 = no data, 0 = not water, 1 = water
  JRCWaterHand  JRC permanent water (optional), used to break down false positives
All chips are 512 x 512 pixels at about 10 m.

The label marks all WATER, including rivers and lakes, not only flood water.

Run: python -m ml.datasets.sen1floods11 --config ml/configs/flood_seg.yaml
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.datasets.make_splits import SPLITS, attach_split
from ml.datasets.transforms import random_crop, random_flip_rot

_NAME = re.compile(r"^(?P<event>[A-Za-z\-]+)_(?P<chip>\d+)_(?P<layer>S1Hand|LabelHand|JRCWaterHand)\.tif$")
S1_CLIP = [(-30.0, 5.0), (-40.0, 0.0)]  # dB ranges for VV and VH; outliers are clipped


def scan(root: str | Path) -> pd.DataFrame:
    chips: dict = {}
    for p in Path(root).rglob("*.tif"):
        m = _NAME.match(p.name)
        if m:
            key = (m["event"], m["chip"])
            chips.setdefault(key, {"event": m["event"], "chip": m["chip"]})[m["layer"]] = p.as_posix()
    df = pd.DataFrame(list(chips.values()))
    for col in ("S1Hand", "LabelHand", "JRCWaterHand"):
        if col not in df:
            df[col] = None
    return df


def read_raster(path: str) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        return src.read().astype(np.float32)  # (bands, H, W)


def load_s1(path: str) -> np.ndarray:
    x = read_raster(path)
    for b, (lo, hi) in enumerate(S1_CLIP):
        x[b] = np.clip(x[b], lo, hi)  # NaN stays NaN
    return x


def band_stats(df: pd.DataFrame, max_chips: int = 200, seed: int = 0) -> dict:
    """Per-band mean and std over valid pixels of TRAINING chips only (no peeking at val/test)."""
    sample = df.sample(min(len(df), max_chips), random_state=seed)
    vals = []
    for path in sample["S1Hand"]:
        x = load_s1(path)
        vals.append(x[:, np.isfinite(x).all(axis=0)])
    v = np.concatenate(vals, axis=1).astype(np.float64)
    return {"mean": v.mean(axis=1).tolist(), "std": v.std(axis=1).clip(1e-6).tolist()}


def normalise(x: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    mean = np.asarray(stats["mean"], np.float32)[:, None, None]
    std = np.asarray(stats["std"], np.float32)[:, None, None]
    finite = np.isfinite(x).all(axis=0)
    z = np.where(np.isfinite(x), (x - mean) / std, 0.0).astype(np.float32)
    return z, finite


class FloodDataset(Dataset):
    """Returns (x (2,H,W), target (1,H,W), valid (1,H,W))."""

    def __init__(self, df: pd.DataFrame, stats: dict, augment: bool = False, crop_size: int | None = None):
        self.records = df.to_dict("records")
        if not self.records:
            raise ValueError("Empty flood dataset")
        self.stats, self.augment, self.crop_size = stats, augment, crop_size
        self.events = [r["event"] for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        rec = self.records[i]
        x, finite = normalise(load_s1(rec["S1Hand"]), self.stats)
        label = read_raster(rec["LabelHand"])[0]
        arrs = [x.transpose(1, 2, 0), (label == 1).astype(np.float32), ((label >= 0) & finite).astype(np.float32)]
        if self.augment:
            if self.crop_size:
                arrs = random_crop(arrs, self.crop_size)
            arrs = random_flip_rot(arrs)
        hwc, t, v = (np.ascontiguousarray(a) for a in arrs)
        return torch.from_numpy(hwc.transpose(2, 0, 1).copy()), torch.from_numpy(t)[None], torch.from_numpy(v)[None]


def main() -> None:
    from ml.common.config import parse_args_and_config

    cfg = parse_args_and_config("Build the Sen1Floods11 manifest")
    d = cfg["flood_data"]
    df = scan(d["raw_root"])
    if df.empty:
        raise SystemExit(f"No Sen1Floods11 chips under {d['raw_root']}")
    df = df[df["S1Hand"].notna() & df["LabelHand"].notna()].sort_values(["event", "chip"])
    out = Path(d["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("Chips per event (use these names in flood_data.splits):")
    print(df.groupby("event").size().to_string())
    if all(d["splits"].get(s) for s in SPLITS):
        sp = attach_split(df, d["splits"])
        print("\nChips per split:\n" + sp["split"].value_counts().to_string())
        assert (sp.groupby("event")["split"].nunique() == 1).all()
        print("Leakage check passed: every event is in exactly one split.")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
