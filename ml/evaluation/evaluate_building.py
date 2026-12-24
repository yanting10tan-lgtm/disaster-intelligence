"""Score a building segmentation checkpoint on val or test events, overall and per event.

Run: python -m ml.evaluation.evaluate_building --checkpoint model_artifacts/building_seg/<run>/best.pt --split test
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.common.repro import get_device
from ml.common.tracking import start_run
from ml.datasets.seg_dataset import BuildingSegDataset
from ml.evaluation.common import eval_args, report_path, write_report
from ml.evaluation.seg_metrics import seg_scores
from ml.segmentation.engine import collect_counts
from ml.segmentation.models import build_seg_model


def main() -> None:
    args = eval_args("Evaluate building segmentation")
    out = report_path(args.checkpoint, "building", args.split, args.rerun_test)
    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg, thr = ckpt["config"], ckpt["threshold"]
    model = build_seg_model(cfg["model"], ckpt["in_channels"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    data = cfg["data"]
    tiles_csv = str(Path(data["paths"]["manifests_dir"]) / "seg_tiles.csv")
    ds = BuildingSegDataset(tiles_csv, data["splits"], args.split)
    counts, per_event = collect_counts(model, DataLoader(ds, batch_size=8), device, [thr], ds.events)
    report = {"checkpoint": args.checkpoint, "split": args.split, "events": sorted(set(ds.events)),
              "threshold": thr, "n_tiles": len(ds), "overall": seg_scores(**counts[thr]),
              "per_event": {e: seg_scores(**c) for e, c in sorted(per_event.items())}}
    write_report(out, report)
    o = report["overall"]
    print(f"{args.split}: IoU {o['iou']:.4f}  F1 {o['f1']:.4f}  P {o['precision']:.4f}  R {o['recall']:.4f}")
    with start_run(cfg["experiment"], f"{cfg['run_name']}-{args.split}-eval", {"checkpoint": args.checkpoint}) as t:
        t.metrics({f"{args.split}_{k}": v for k, v in o.items()})
        t.artifact(out)


if __name__ == "__main__":
    main()
