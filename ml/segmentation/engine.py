"""Shared training loop for both segmentation models (buildings and floods).

Datasets yield (x, target, valid). The best epoch is chosen by validation IoU, then the
decision threshold is tuned on validation events and saved in best.pt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ml.common.losses import MaskedBCEDiceLoss
from ml.common.repro import get_device
from ml.common.tracking import start_run
from ml.common.training import EarlyStopping, make_run_dir
from ml.evaluation.seg_metrics import EMPTY, add_counts, confusion_counts, seg_scores
from ml.segmentation.models import build_seg_model

THRESHOLDS = [round(float(t), 2) for t in np.arange(0.2, 0.81, 0.05)]


@torch.no_grad()
def collect_counts(model, loader, device, thresholds, events=None) -> tuple[dict, dict]:
    """Returns ({threshold: counts}, {event: counts at thresholds[0]}) over the whole loader."""
    model.eval()
    per_t = {t: dict(EMPTY) for t in thresholds}
    per_event: dict = {}
    i = 0
    for x, y, v in loader:
        prob = torch.sigmoid(model(x.to(device)).float())
        y, v = y.to(device) > 0.5, v.to(device) > 0.5
        for t in thresholds:
            add_counts(per_t[t], confusion_counts(prob > t, y, v))
        if events is not None:
            for j in range(x.size(0)):
                ev = per_event.setdefault(events[i + j], dict(EMPTY))
                add_counts(ev, confusion_counts(prob[j] > thresholds[0], y[j], v[j]))
        i += x.size(0)
    return per_t, per_event


def fit(cfg: dict, train_ds, val_ds, in_channels: int, extra_ckpt: dict, dataset_file: str) -> Path:
    tr = cfg["train"]
    device = get_device()
    kw = dict(batch_size=tr["batch_size"], num_workers=tr["num_workers"], pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > tr["batch_size"], **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = build_seg_model(cfg["model"], in_channels).to(device)
    loss_fn = MaskedBCEDiceLoss(tr["bce_weight"])
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tr["epochs"])
    use_amp = tr["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(tr["early_stopping_patience"])
    max_batches = tr.get("max_batches_per_epoch") or 0
    run_dir = make_run_dir(cfg["output_dir"], cfg["run_name"])
    best_iou, t_start = -1.0, time.time()

    with start_run(cfg["experiment"], cfg["run_name"], cfg, dataset_file) as tracker:
        tracker.params({"n_train": len(train_ds), "n_val": len(val_ds), "device": device.type,
                        "run_dir": run_dir.as_posix()})
        for epoch in range(1, tr["epochs"] + 1):
            model.train()
            running, seen = 0.0, 0
            for b, (x, y, v) in enumerate(tqdm(train_dl, desc=f"epoch {epoch}", leave=False)):
                if max_batches and b >= max_batches:
                    break
                x, y, v = x.to(device), y.to(device), v.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(x)
                loss = loss_fn(logits.float(), y, v)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
                scaler.step(opt)
                scaler.update()
                running, seen = running + loss.item() * x.size(0), seen + x.size(0)
            sched.step()
            counts, _ = collect_counts(model, val_dl, device, [0.5])
            val = seg_scores(**counts[0.5])
            tracker.metrics({"train_loss": running / max(seen, 1), **{f"val_{k}": x for k, x in val.items()}}, epoch)
            print(f"epoch {epoch:3d}  loss {running / max(seen, 1):.4f}  val IoU {val['iou']:.4f}  "
                  f"P {val['precision']:.3f}  R {val['recall']:.3f}")
            ckpt = {"model_state": model.state_dict(), "config": cfg, "epoch": epoch, "in_channels": in_channels,
                    "threshold": 0.5, **extra_ckpt}
            if val["iou"] > best_iou:
                best_iou = val["iou"]
                torch.save(ckpt, run_dir / "best.pt")
            if stopper.step(val["iou"]):
                print(f"Early stopping: no val IoU gain for {stopper.patience} epochs")
                break

        # Tune the decision threshold of the best epoch on VALIDATION events only.
        best = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model_state"])
        counts, _ = collect_counts(model, val_dl, device, THRESHOLDS)
        scored = {t: seg_scores(**c) for t, c in counts.items()}
        thr = max(scored, key=lambda t: (scored[t]["iou"], -abs(t - 0.5)))
        best["threshold"] = thr
        torch.save(best, run_dir / "best.pt")
        summary = {"best_epoch": best["epoch"], "threshold": thr, "val": scored[thr],
                   "train_minutes": round((time.time() - t_start) / 60, 1)}
        (run_dir / "best_val_metrics.json").write_text(json.dumps(summary, indent=2))
        tracker.metrics({"best_val_iou": scored[thr]["iou"], "threshold": thr})
        tracker.artifact(run_dir / "best_val_metrics.json")
    print(f"Best epoch {best['epoch']}; threshold {thr} -> val IoU {scored[thr]['iou']:.4f}; saved in {run_dir}")
    return run_dir
