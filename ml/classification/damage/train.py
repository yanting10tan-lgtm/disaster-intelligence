"""Train the Siamese damage classifier ("strong" setup: EfficientNet-B2, focal loss, balanced sampling).

Run:   python -m ml.classification.damage.train --config ml/configs/damage_cls.yaml
Quick smoke test: add  --set train.epochs=1 train.max_batches_per_epoch=5

The best epoch is chosen by validation macro F1 (not accuracy: most buildings are undamaged).
A temperature is then fitted on validation crops so the confidences are calibrated.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from ml.classification.damage.siamese import build_damage_model
from ml.common.config import parse_args_and_config
from ml.common.losses import build_cls_loss
from ml.common.repro import get_device, seed_everything
from ml.common.tracking import start_run
from ml.common.training import EarlyStopping, make_run_dir
from ml.datasets.damage_dataset import DamageCropDataset
from ml.evaluation.calibration import fit_temperature, softmax_t
from ml.evaluation.cls_metrics import classification_scores


def inverse_sqrt_weights(labels: list[int], num_classes: int) -> np.ndarray:
    counts = Counter(labels)
    w = 1.0 / np.sqrt([max(counts.get(c, 0), 1) for c in range(num_classes)])
    return w / w.mean()


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for pre, post, y in loader:
        out.append(model(pre.to(device), post.to(device)).float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(out), np.concatenate(ys)


def train(cfg: dict) -> Path:
    data, tr, m = cfg["data"], cfg["train"], cfg["model"]
    seed_everything(data["seed"])
    device = get_device()
    crops_csv = str(Path(data["paths"]["manifests_dir"]) / "damage_crops.csv")
    names = data["damage_classes"]
    train_ds = DamageCropDataset(crops_csv, data["splits"], "train", augment=True)
    val_ds = DamageCropDataset(crops_csv, data["splits"], "val")
    labels = train_ds.labels
    print("Train class counts:", dict(sorted(Counter(labels).items())))

    weight = None
    if tr["class_weighting"] == "inverse_sqrt":
        weight = torch.tensor(inverse_sqrt_weights(labels, m["num_classes"]), dtype=torch.float32, device=device)
    loss_fn = build_cls_loss(tr["loss"], weight, tr["label_smoothing"], tr["focal_gamma"]).to(device)
    sampler = None
    if tr["sampler"] == "balanced":  # oversample rare classes (inverse square-root frequency)
        w = inverse_sqrt_weights(labels, m["num_classes"])[labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(labels), replacement=True)
    kw = dict(batch_size=tr["batch_size"], num_workers=tr["num_workers"], pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)

    model = build_damage_model(m).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    warmup = tr["warmup_epochs"]
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(tr["epochs"] - warmup, 1))
    sched = cosine if not warmup else torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, warmup), cosine], [warmup])
    use_amp = tr["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(tr["early_stopping_patience"])
    max_batches = tr.get("max_batches_per_epoch") or 0
    run_dir = make_run_dir(cfg["output_dir"], cfg["run_name"])
    best_f1, t_start = -1.0, time.time()

    with start_run(cfg["experiment"], cfg["run_name"], cfg, crops_csv) as tracker:
        tracker.params({"n_train": len(train_ds), "n_val": len(val_ds), "device": device.type,
                        "run_dir": run_dir.as_posix()})
        for epoch in range(1, tr["epochs"] + 1):
            model.train()
            running, seen = 0.0, 0
            for b, (pre, post, y) in enumerate(tqdm(train_dl, desc=f"epoch {epoch}", leave=False)):
                if max_batches and b >= max_batches:
                    break
                pre, post, y = pre.to(device), post.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(pre, post)
                loss = loss_fn(logits.float(), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                running, seen = running + loss.item() * y.size(0), seen + y.size(0)
            sched.step()
            logits, y_val = predict_logits(model, val_dl, device)
            val = classification_scores(y_val, softmax_t(logits), names)
            tracker.metrics({"train_loss": running / max(seen, 1), "val_macro_f1": val["macro_f1"],
                             "val_accuracy": val["accuracy"],
                             **{f"val_f1_{c}": val["per_class"][c]["f1"] for c in names}}, epoch)
            print(f"epoch {epoch:3d}  loss {running / max(seen, 1):.4f}  val macro-F1 {val['macro_f1']:.4f}  "
                  f"acc {val['accuracy']:.4f}")
            if val["macro_f1"] > best_f1:
                best_f1 = val["macro_f1"]
                torch.save({"model_state": model.state_dict(), "config": cfg, "epoch": epoch,
                            "temperature": 1.0, "task": "damage_classification"}, run_dir / "best.pt")
            if stopper.step(val["macro_f1"]):
                print(f"Early stopping: no val macro-F1 gain for {stopper.patience} epochs")
                break

        best = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model_state"])
        logits, y_val = predict_logits(model, val_dl, device)
        temperature = fit_temperature(logits, y_val)
        best["temperature"] = temperature
        torch.save(best, run_dir / "best.pt")
        val = classification_scores(y_val, softmax_t(logits, temperature), names)
        summary = {"best_epoch": best["epoch"], "temperature": temperature,
                   "val_ece_before": classification_scores(y_val, softmax_t(logits), names)["ece"],
                   "val": val, "train_minutes": round((time.time() - t_start) / 60, 1)}
        (run_dir / "best_val_metrics.json").write_text(json.dumps(summary, indent=2))
        tracker.metrics({"best_val_macro_f1": val["macro_f1"], "temperature": temperature, "val_ece": val["ece"]})
        tracker.artifact(run_dir / "best_val_metrics.json")
    print(f"Best epoch {best['epoch']}; val macro-F1 {val['macro_f1']:.4f}; temperature {temperature:.2f}; "
          f"saved in {run_dir}")
    return run_dir


if __name__ == "__main__":
    train(parse_args_and_config("Train damage classifier"))
