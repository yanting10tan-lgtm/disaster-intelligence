"""Scan the raw xBD folders and write data/manifests/xbd_manifest.csv (one row per pre/post pair).

Run: python -m ml.datasets.build_manifest --config ml/configs/data.yaml
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from ml.common.config import parse_args_and_config
from ml.datasets.xbd_labels import DAMAGE_CLASSES, parse_label_file, parse_name


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        im.verify()  # catches truncated or corrupt files
    with Image.open(path) as im:
        return im.size


def scan_subset(raw_root: Path, subset: str) -> list[dict]:
    img_dir, lbl_dir = raw_root / subset / "images", raw_root / subset / "labels"
    rows = []
    for pre_img in sorted(img_dir.glob("*_pre_disaster.png")):
        event, tile, _ = parse_name(pre_img)
        post_img = img_dir / pre_img.name.replace("_pre_", "_post_")
        row = {"pair_id": f"{subset}/{event}_{tile}", "subset": subset, "event": event, "tile": tile,
               "pre_image": pre_img.as_posix(), "post_image": post_img.as_posix(),
               "pre_label": (lbl_dir / f"{pre_img.stem}.json").as_posix(),
               "post_label": (lbl_dir / f"{post_img.stem}.json").as_posix(), "ok": True, "error": ""}
        try:
            for p in (post_img, Path(row["pre_label"]), Path(row["post_label"])):
                if not p.exists():
                    raise FileNotFoundError(p.name)
            size = image_size(pre_img)
            if image_size(post_img) != size:
                raise ValueError("pre/post size mismatch")
            meta, buildings = parse_label_file(row["post_label"])
            counts = Counter(b.damage for b in buildings)
            row.update(width=size[0], height=size[1], disaster_type=meta.get("disaster_type", ""),
                       n_buildings=len(buildings))
            for c in DAMAGE_CLASSES + ["un-classified"]:
                row[f"n_{c.replace('-', '_')}"] = counts.get(c, 0)
        except Exception as e:  # record the problem instead of crashing the scan
            row.update(ok=False, error=f"{type(e).__name__}: {e}")
        rows.append(row)
    return rows


def main() -> None:
    cfg = parse_args_and_config("Build the xBD manifest")
    raw_root, out_dir = Path(cfg["paths"]["raw_root"]), Path(cfg["paths"]["manifests_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for subset in cfg["xbd"]["subsets"]:
        if (raw_root / subset / "images").exists():
            rows += scan_subset(raw_root, subset)
        else:
            print(f"[skip] {raw_root / subset / 'images'} not found")
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No image pairs found. Check paths.raw_root and xbd.subsets in data.yaml.")

    cap = cfg["xbd"].get("max_pairs_per_event")
    if cap:  # fixed-seed shuffle, then keep the first `cap` pairs of each event
        df = df.sample(frac=1.0, random_state=cfg["seed"]).groupby("event").head(cap)
    df = df.sort_values("pair_id").reset_index(drop=True)
    df.to_csv(out_dir / "xbd_manifest.csv", index=False)

    ok = df[df["ok"]]
    summary = ok.groupby(["event", "disaster_type"]).agg(
        pairs=("pair_id", "size"), buildings=("n_buildings", "sum"),
        minor=("n_minor_damage", "sum"), major=("n_major_damage", "sum"), destroyed=("n_destroyed", "sum"))
    print(summary.to_string())
    print(f"\n{len(ok)} usable pairs, {int((~df['ok']).sum())} failed (see the 'error' column)")


if __name__ == "__main__":
    main()
