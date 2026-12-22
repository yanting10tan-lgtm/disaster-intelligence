"""MLFlow Wrapper: Every training and evaluation run logs its config, split and metrics

   The tracking store is set by the MLFLOW_TRACKING_URI environment variable (default: sqlite///mlflow.db in the current folder)
   """

from __future__ import annotations
import hashlib
from pathlib import Path
import os

from contextlib import contextmanager


os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out

def file_version(path: str | Path) -> str:
    """Short hash of a manifest file: the dataset version logged with every run."""
    p = Path(path)
    if not p.exists():
        return "missing"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]

class Tracker:
    def __init__(self, mlflow):
        self.mlflow = mlflow

    def params(self, params: dict) -> None:
        self.mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def metrics(self, metrics: dict, step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v,(int, float)) and v == v}
        self.mlflow.log_metrics(clean, step=step)

    def artifact(self, path: str | Path) -> None:
        self.mlflow.log_artifact(str(path))

@contextmanager
def start_run(experiment: str, run_name: str, config: dict, dataset_file: str | None = None):
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        t = Tracker(mlflow)
        t.params(flatten({k: v for k, v in config.items() if k != "data"}))
        if dataset_file:
            mlflow.set_tag("dataset_version", file_version(dataset_file))
        yield t
