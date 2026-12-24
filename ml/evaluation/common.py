"""Shared helpers for the evaluation scripts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def eval_args(description: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--checkpoint", required=True, help="path to best.pt")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--rerun-test", action="store_true", help="overwrite an existing test report (be honest about it)")
    return ap.parse_args()


def report_path(checkpoint: str, prefix: str, split: str, rerun_test: bool) -> Path:
    """Test events are scored once. A second test run needs --rerun-test, and you should say so."""
    path = Path(checkpoint).parent / f"{prefix}_report_{split}.json"
    if split == "test" and path.exists() and not rerun_test:
        raise SystemExit(f"{path} already exists: this model was already scored on test. "
                         "Use --rerun-test only if you must, and report that you did.")
    return path


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2))
    print(f"Report written to {path}")
