"""Event-based splits. Whole disaster events go to train, val or test, never split across them.

Run (after tiling and crops): python -m ml.datasets.make_splits --config ml/configs/data.yaml
It fails if an event is in two splits and prints the leakage check.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml.common.config import parse_args_and_config

SPLITS = ("train", "val", "test")


def event_to_split(splits: dict) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for split in SPLITS:
        for event in splits.get(split) or []:
            if event in mapping:
                raise ValueError(f"Event {event!r} is in both {mapping[event]} and {split}")
            mapping[event] = split
    return mapping


def attach_split(df: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Add a 'split' column from the event; rows of unassigned events are dropped."""
    out = df.assign(split=df["event"].map(event_to_split(splits)))
    return out[out["split"].notna()].reset_index(drop=True)


def select(df: pd.DataFrame, splits: dict, split: str) -> pd.DataFrame:
    out = attach_split(df, splits)
    return out[out["split"] == split].reset_index(drop=True)


def main() -> None:
    cfg = parse_args_and_config("Check event splits")
    splits = cfg["splits"]
    if not all(splits.get(s) for s in SPLITS):
        raise SystemExit("Fill splits.train, splits.val and splits.test in data.yaml first.")
    mdir = Path(cfg["paths"]["manifests_dir"])
    manifest = pd.read_csv(mdir / "xbd_manifest.csv")
    unknown = set(event_to_split(splits)) - set(manifest["event"])
    if unknown:
        raise SystemExit(f"Events in data.yaml but not in the manifest: {sorted(unknown)}")

    tiles = attach_split(pd.read_csv(mdir / "seg_tiles.csv"), splits)
    crops = attach_split(pd.read_csv(mdir / "damage_crops.csv"), splits)
    print("Tiles per split:\n" + tiles["split"].value_counts().to_string())
    print("\nCrops per split and class:\n" + pd.crosstab(crops["split"], crops["label_name"]).to_string())
    for name, df in (("tiles", tiles), ("crops", crops)):
        for col in ("event", "pair_id"):
            assert (df.groupby(col)["split"].nunique() == 1).all(), f"{name}: a {col} is in two splits"
    print("\nLeakage check passed: no event or image pair appears in more than one split.")


if __name__ == "__main__":
    main()
