"""One row per 250 m grid cell: features from model predictions, target from xBD labels.

TARGET (from ground-truth labels only):
  high_impact = 1 if at least `severe_share` (default 25%) of the labelled buildings in the cell
  are major-damage or destroyed, else 0. Cells with fewer than `min_buildings` (default 3)
  labelled buildings are dropped. This is "a mapped area falls into a predefined high-impact
  category" from the spec. It is NOT a measure of casualties or emergency need.

FEATURES (from the damage model's out-of-fold predictions; no labels):
  n_buildings            labelled building footprints in the cell
  pred_mean_p_<class>    mean predicted probability of each damage class
  pred_frac_severe       share of buildings predicted major-damage or destroyed
  pred_expected_damage   mean of sum_k p_k * k / 3 (0 = all no-damage, 1 = all destroyed)
  pred_mean_confidence   mean top-class probability
  pred_mean_entropy      mean normalised predictive entropy (model uncertainty)
  disaster_type          xBD metadata (flooding, wind, fire, ...)

Run: python -m ml.impact_prediction.build_dataset --config ml/configs/impact.yaml
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.config import parse_args_and_config

SEVERE = ["major-damage", "destroyed"]
EARTH_RADIUS_M = 6_371_000.0


def assign_cells(lon: np.ndarray, lat: np.ndarray, cell_m: float) -> np.ndarray:
    """Local equirectangular projection around the event's mean latitude (fine at city scale)."""
    lat0 = np.deg2rad(np.nanmean(lat))
    x = EARTH_RADIUS_M * np.deg2rad(lon) * np.cos(lat0)
    y = EARTH_RADIUS_M * np.deg2rad(lat)
    return np.array([f"{a}_{b}" for a, b in zip(np.floor(x / cell_m).astype(int), np.floor(y / cell_m).astype(int))])


def cell_rows(g: pd.DataFrame, names: list[str]) -> dict:
    p = g[[f"p_{n}" for n in names]].to_numpy(dtype=float)
    k = np.arange(len(names))
    ent = -(np.clip(p, 1e-12, 1) * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(len(names))
    row = {"n_buildings": len(g), "disaster_type": g["disaster_type"].iloc[0]}
    for j, n in enumerate(names):
        row[f"pred_mean_p_{n}"] = float(p[:, j].mean())
    row["pred_frac_severe"] = float(np.isin(p.argmax(1), [names.index(s) for s in SEVERE]).mean())
    row["pred_expected_damage"] = float(((p * k).sum(1) / (len(names) - 1)).mean())
    row["pred_mean_confidence"] = float(p.max(1).mean())
    row["pred_mean_entropy"] = float(ent.mean())
    row["true_severe_share"] = float(g["label_name"].isin(SEVERE).mean())  # target source only
    return row


def main() -> None:
    cfg = parse_args_and_config("Build the regional impact dataset")
    ic, names = cfg["impact"], cfg["data"]["damage_classes"]
    b = pd.read_csv(ic["building_predictions"]).dropna(subset=["lon", "lat"])
    rows = []
    for event, g in b.groupby("event"):
        g = g.assign(cell=assign_cells(g["lon"].to_numpy(), g["lat"].to_numpy(), ic["cell_size_m"]))
        for cell, c in g.groupby("cell"):
            rows.append({"event": event, "cell": cell, **cell_rows(c, names)})
    df = pd.DataFrame(rows)
    df = df[df["n_buildings"] >= ic["target"]["min_buildings"]].reset_index(drop=True)
    df["high_impact"] = (df["true_severe_share"] >= ic["target"]["severe_share"]).astype(int)
    out = Path(ic["dataset"])
    df.to_csv(out, index=False)
    print(df.groupby("event").agg(cells=("cell", "size"), high_impact_rate=("high_impact", "mean")).to_string())
    print(f"\n{len(df)} cells, {df['high_impact'].mean():.1%} high impact. Wrote {out}")


if __name__ == "__main__":
    main()
