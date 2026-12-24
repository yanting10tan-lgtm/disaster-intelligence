"""Score a damage checkpoint on val or test events: macro F1, per-class F1, confusion matrix, ECE.

Run: python -m ml.evaluation.evaluate_damage --checkpoint model_artifacts/damage_cls/<run>/best.pt --split test
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.classification.damage.siamese import build_damage_model
from ml.classification.damage.train import predict_logits
from ml.common.repro import get_device
from ml.common.tracking import start_run
from ml.datasets.damage_dataset import DamageCropDataset
from ml.evaluation.calibration import softmax_t
from ml.evaluation.cls_metrics import classification_scores, plot_confusion_matrix
from ml.evaluation.common import eval_args, report_path, write_report


def load_damage_model(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_damage_model(ckpt["config"]["model"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def main() -> None:
    args = eval_args("Evaluate damage classifier")
    out = report_path(args.checkpoint, "damage", args.split, args.rerun_test)
    device = get_device()
    model, ckpt = load_damage_model(args.checkpoint, device)
    cfg = ckpt["config"]
    data, names = cfg["data"], cfg["data"]["damage_classes"]
    ds = DamageCropDataset(str(Path(data["paths"]["manifests_dir"]) / "damage_crops.csv"), data["splits"], args.split)
    logits, y = predict_logits(model, DataLoader(ds, batch_size=128), device)
    probs = softmax_t(logits, ckpt["temperature"])
    events = ds.df["event"].to_numpy()
    report = {"checkpoint": args.checkpoint, "split": args.split, "events": sorted(set(events)),
              "temperature": ckpt["temperature"], "overall": classification_scores(y, probs, names),
              "per_event": {e: classification_scores(y[events == e], probs[events == e], names)
                            for e in sorted(set(events))}}
    write_report(out, report)
    cm_path = out.with_name(f"confusion_{args.split}.png")
    plot_confusion_matrix(report["overall"]["confusion_matrix"], names, cm_path)
    o = report["overall"]
    print(f"{args.split}: macro-F1 {o['macro_f1']:.4f}  accuracy {o['accuracy']:.4f}  ECE {o['ece']:.4f}")
    for c in names:
        pc = o["per_class"][c]
        print(f"  {c:13s} P {pc['precision']:.3f}  R {pc['recall']:.3f}  F1 {pc['f1']:.3f}  n={pc['support']}")
    with start_run(cfg["experiment"], f"{cfg['run_name']}-{args.split}-eval", {"checkpoint": args.checkpoint}) as t:
        t.metrics({f"{args.split}_macro_f1": o["macro_f1"], f"{args.split}_accuracy": o["accuracy"],
                   f"{args.split}_ece": o["ece"], **{f"{args.split}_f1_{c}": o["per_class"][c]["f1"] for c in names}})
        t.artifact(out)
        t.artifact(cm_path)


if __name__ == "__main__":
    main()
