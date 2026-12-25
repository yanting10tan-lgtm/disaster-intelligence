"""Out-of-fold damage predictions for every labelled building: the inputs of the impact model.

Why: predictions on events the damage model trained on are much cleaner than on new events.
An impact model trained on them would look better than it is. So training events are split
into K folds of whole events; a damage model trained without fold k predicts fold k.
Val and test events are predicted by your final (sweep-winning) damage model.

Output: data/manifests/impact_building_predictions.csv
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ml.classification.damage.train import predict_logits, train
from ml.common.config import apply_overrides, load_config, resolve
from ml.common.repro import get_device
from ml.datasets.damage_dataset import DamageCropDataset
from ml.datasets.make_splits import attach_split
from ml.evaluation.calibration import softmax_t
from ml.evaluation.evaluate_damage import load_damage_model


def predict_rows(checkpoint: str, crops: pd.DataFrame, names: list[str], source: str, device) -> pd.DataFrame:
    model, ckpt = load_damage_model(checkpoint, device)
    logits, _ = predict_logits(model, DataLoader(DamageCropDataset(crops, None, None), batch_size=128), device)
    probs = softmax_t(logits, ckpt["temperature"])
    keep = ["event", "pair_id", "uid", "disaster_type", "label", "label_name", "lon", "lat"]
    out = crops[keep].reset_index(drop=True).copy()
    for j, n in enumerate(names):
        out[f"p_{n}"] = probs[:, j]
    out["pred_source"] = source
    return out


def finished_run(fold_cfg: dict) -> Path | None:
    """Newest completed run with exactly these settings, so a disconnect does not repeat finished folds."""
    for run in sorted(Path(fold_cfg["output_dir"]).glob(f"*-{fold_cfg['run_name']}"), reverse=True):
        if (run / "best_val_metrics.json").exists():  # only written when training has finished
            old = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["config"]
            if all(old[k] == fold_cfg[k] for k in ("data", "model", "train")):
                return run
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--final-checkpoint", required=True)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = resolve(apply_overrides(load_config(args.config), args.set))
    data, names, device = cfg["data"], cfg["data"]["damage_classes"], get_device()
    mdir = Path(data["paths"]["manifests_dir"])
    crops = attach_split(pd.read_csv(mdir / "damage_crops.csv"), data["splits"])

    train_events = sorted(data["splits"]["train"])
    if len(train_events) < args.folds:
        raise SystemExit(f"Need at least {args.folds} training events")
    shuffled = list(np.random.default_rng(data["seed"]).permutation(train_events))
    folds = [sorted(str(e) for e in shuffled[i::args.folds]) for i in range(args.folds)]

    parts = []
    for k, held_out in enumerate(folds):
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["data"]["splits"]["train"] = [e for e in train_events if e not in held_out]
        fold_cfg["run_name"] = f"{cfg['run_name']}-crossfit{k}"
        fold_cfg["output_dir"] = f"{cfg['output_dir']}_crossfit"
        print(f"\nFold {k}: training without {held_out}")
        run_dir = finished_run(fold_cfg)
        if run_dir:
            print(f"Already finished, reusing {run_dir}")
        else:
            run_dir = train(fold_cfg)
        parts.append(predict_rows(str(run_dir / "best.pt"), crops[crops["event"].isin(held_out)],
                                  names, f"oof_fold{k}", device))
    parts.append(predict_rows(args.final_checkpoint, crops[crops["split"].isin(["val", "test"])],
                              names, "final_model", device))
    out = mdir / "impact_building_predictions.csv"
    pd.concat(parts, ignore_index=True).to_csv(out, index=False)
    print(f"Wrote {sum(len(p) for p in parts)} building predictions to {out}")


if __name__ == "__main__":
    main()
