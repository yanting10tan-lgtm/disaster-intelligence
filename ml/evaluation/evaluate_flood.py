"""Score a flood checkpoint on val or test events, with a false-positive breakdown.

False positives are split into pixels on JRC permanent water (rivers, lakes: the label marks
all water, so these often reflect label or season differences), within 2 pixels of true water
(boundary errors) and elsewhere (radar shadow, smooth tarmac, and so on).

Run: python -m ml.evaluation.evaluate_flood --checkpoint model_artifacts/flood_seg/<run>/best.pt --split test
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch

from ml.common.repro import get_device
from ml.common.tracking import start_run
from ml.datasets.make_splits import select
from ml.datasets.sen1floods11 import load_s1, normalise, read_raster
from ml.evaluation.common import eval_args, report_path, write_report
from ml.evaluation.seg_metrics import EMPTY, add_counts, confusion_counts, seg_scores
from ml.segmentation.models import build_seg_model


def main() -> None:
    args = eval_args("Evaluate flood segmentation")
    out = report_path(args.checkpoint, "flood", args.split, args.rerun_test)
    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg, stats, thr = ckpt["config"], ckpt["band_stats"], ckpt["threshold"]
    model = build_seg_model(cfg["model"], ckpt["in_channels"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    df = select(pd.read_csv(cfg["flood_data"]["manifest"]), cfg["flood_data"]["splits"], args.split)
    overall, per_event = dict(EMPTY), {}
    fp_kind = {"permanent_water": 0, "near_true_water": 0, "elsewhere": 0}
    for rec in df.to_dict("records"):
        x, finite = normalise(load_s1(rec["S1Hand"]), stats)
        label = read_raster(rec["LabelHand"])[0]
        with torch.no_grad():
            prob = torch.sigmoid(model(torch.from_numpy(x)[None].to(device)).float())[0, 0].cpu().numpy()
        pred, truth, valid = prob > thr, label == 1, (label >= 0) & finite
        c = confusion_counts(torch.from_numpy(pred), torch.from_numpy(truth), torch.from_numpy(valid))
        add_counts(overall, c)
        add_counts(per_event.setdefault(rec["event"], dict(EMPTY)), c)
        fp = pred & ~truth & valid
        jrc = rec.get("JRCWaterHand")
        perm = read_raster(jrc)[0] > 0 if isinstance(jrc, str) else np.zeros_like(fp)
        near = cv2.dilate(truth.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fp_kind["permanent_water"] += int((fp & perm).sum())
        fp_kind["near_true_water"] += int((fp & ~perm & near).sum())
        fp_kind["elsewhere"] += int((fp & ~perm & ~near).sum())

    report = {"checkpoint": args.checkpoint, "split": args.split, "events": sorted(per_event),
              "threshold": thr, "n_chips": len(df), "overall": seg_scores(**overall),
              "per_event": {e: seg_scores(**c) for e, c in sorted(per_event.items())},
              "false_positive_pixels_by_kind": fp_kind}
    write_report(out, report)
    o = report["overall"]
    print(f"{args.split}: IoU {o['iou']:.4f}  F1 {o['f1']:.4f}  P {o['precision']:.4f}  R {o['recall']:.4f}  "
          f"FPR {o['fpr']:.4f}")
    print("False positives by kind:", fp_kind)
    with start_run(cfg["experiment"], f"{cfg['run_name']}-{args.split}-eval", {"checkpoint": args.checkpoint}) as t:
        t.metrics({f"{args.split}_{k}": v for k, v in o.items()})
        t.artifact(out)


if __name__ == "__main__":
    main()
