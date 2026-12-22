"""Small hyperparameter sweep: run each named setting from ml/configs/sweeps.yaml, pick the
winner by its VALIDATION score, and keep a CSV of every run.

Run all settings:   python -m ml.sweep --task building
Run one setting:    python -m ml.sweep --task building --only lr3e-4     (one per Colab session)
Show the table:     python -m ml.sweep --task building --summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.common.config import apply_overrides, load_config, resolve

TRAINERS = {
    "building": ("ml.segmentation.building.train", "iou"),
    "damage": ("ml.classification.damage.train", "macro_f1"),
    "flood": ("ml.segmentation.flood.train", "iou"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TRAINERS))
    ap.add_argument("--only", default=None, help="run just this setting name")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--sweeps", default="ml/configs/sweeps.yaml")
    args = ap.parse_args()

    spec = load_config(args.sweeps)[args.task]
    base = load_config(spec["config"])
    out_csv = Path(base["output_dir"]) / "sweep_results.csv"
    module_name, metric = TRAINERS[args.task]

    if not args.summary:
        import importlib

        train = importlib.import_module(module_name).train
        names = [args.only] if args.only else list(spec["settings"])
        for name in names:
            overrides = spec["settings"][name] + [f"run_name={base['run_name']}-{name}"]
            cfg = resolve(apply_overrides(base, overrides))
            print(f"\n=== {args.task}: {name}  {overrides}")
            run_dir = train(cfg)
            summary = json.loads((run_dir / "best_val_metrics.json").read_text())
            row = {"setting": name, "overrides": " ".join(overrides), f"val_{metric}": summary["val"][metric],
                   "best_epoch": summary["best_epoch"], "checkpoint": (run_dir / "best.pt").as_posix()}
            pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)

    if out_csv.exists():
        df = pd.read_csv(out_csv).sort_values(f"val_{metric}", ascending=False)
        print("\n" + df.to_string(index=False))
        print(f"\nWinner by validation {metric}: {df.iloc[0]['setting']} -> {df.iloc[0]['checkpoint']}")


if __name__ == "__main__":
    main()
