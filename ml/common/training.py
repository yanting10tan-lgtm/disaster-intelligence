"""Early Stopping and a time-stamped folder per run, so runs never overwrite each other."""
from __future__ import annotations

import time
from pathlib import Path

class EarlyStopping:
    """Stop when the score has not improved for `patience` epochs. patience <= 0 turns it off."""

    def __init__(self, patience: int = 0):
        self.patience, self.best, self.bad = patience, float("-inf"), 0

    def step(self, score: float) -> bool:
        if score > self.best:
            self.best, self.bad = score, 0
            return False
        self.bad += 1
        return 0 < self.patience <= self.bad

def make_run_dir(output_dir: str, run_name: str) -> Path:
        out = Path(output_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}-{run_name}"
        out.mkdir(parents=True, exist_ok=True)
        return out
