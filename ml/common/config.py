"""Loads a YAML config and applies overrides such as --set train.lr = 0.001, which is how
   the sweep changes one setting at a time."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Config file {path} did not parse to a mapping.")
    return config


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """Each override is dotted.key=value". The value is parsed as YAML, so 0.001, true and [a, b] work."""
    config = copy.deepcopy(config)

    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got {item!r}")

        node = config
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)

    return config



def resolve(config: dict) -> dict:
    """Model configs name a shared data config; load it into cfg['data']."""
    if "data_config" in config:
        config["data"] = load_config(config["data_config"])
    return config


def parse_args_and_config(description: str) -> dict:
    """Every script takes --config path [--set key=value ...]."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.lr=0.001")
    args = ap.parse_args()
    return resolve(apply_overrides(load_config(args.config), args.set))
