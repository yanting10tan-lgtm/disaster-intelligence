"""Collect the TEST reports into results/RESULTS.md, so no number is ever typed by hand.

Run: python -m ml.report_results
"""
from __future__ import annotations

import json
from pathlib import Path


def latest(pattern: str) -> Path | None:
    files = sorted(Path("model_artifacts").glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def main() -> None:
    lines = ["# Results on held-out disaster events", "",
             "Every number below is copied by script from a report file. Test events were never used "
             "for training, model selection or threshold tuning.", "",
             "| Model | Test events | Metric | Score | Report |", "| --- | --- | --- | --- | --- |"]
    for prefix, label, keys in [("building", "Building segmentation (ResNet34 U-Net)", ["iou", "f1"]),
                                ("damage", "Damage classification (Siamese CNN)", ["macro_f1", "harmonic_mean_f1", "accuracy"]),
                                ("flood", "Flood segmentation (ResNet34 U-Net, Sentinel-1)", ["iou", "f1", "fpr"])]:
        path = latest(f"*/*/{prefix}_report_test.json")
        if path is None:
            continue
        r = json.loads(path.read_text())
        for k in keys:
            lines.append(f"| {label} | {', '.join(r['events'])} | {k} | {r['overall'][k]:.3f} | `{path.as_posix()}` |")
        if prefix == "damage":
            for c, s in r["overall"]["per_class"].items():
                lines.append(f"| {label} | {', '.join(r['events'])} | F1 {c} | {s['f1']:.3f} | `{path.as_posix()}` |")
    path = latest("impact/*/impact_report.json")
    if path is not None:
        r = json.loads(path.read_text())
        t, b = r["models"][r["selected_model"]]["test"], r["baseline_pred_frac_severe_test"]
        ev = ", ".join(r["test_events"])
        for k in ("pr_auc", "roc_auc", "f1"):
            if t[k] is not None:
                lines.append(f"| Impact model ({r['selected_model']}) | {ev} | {k} | {t[k]:.3f} | `{path.as_posix()}` |")
            if b[k] is not None:
                lines.append(f"| Baseline (share predicted severe) | {ev} | {k} | {b[k]:.3f} | `{path.as_posix()}` |")
    Path("results").mkdir(exist_ok=True)
    Path("results/RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
