"""Rasterise building masks and cut images into tiles; writes data/manifests/seg_tiles.csv.

xBD images are 1024 x 1024; 512 x 512 tiles fit a T4 GPU comfortably.
Run: python -m ml.preprocessing.tiling --config ml/configs/data.yaml
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ml.common.config import parse_args_and_config
from ml.datasets.xbd_labels import parse_label_file
from ml.preprocessing.rasterize import rasterize


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Could not read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def tile_starts(length: int, size: int) -> list[int]:
    """Non-overlapping starts that cover the whole length; the last tile is shifted back to fit."""
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, size))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def main() -> None:
    cfg = parse_args_and_config("Tile images and masks")
    p, size = cfg["paths"], cfg["tiling"]["tile_size"]
    keep_empty = cfg["tiling"]["keep_empty_fraction"]
    rng = np.random.default_rng(cfg["seed"])
    manifest = pd.read_csv(Path(p["manifests_dir"]) / "xbd_manifest.csv")
    rows = []
    for rec in tqdm(manifest[manifest["ok"]].itertuples(), total=int(manifest["ok"].sum()), desc="tiling"):
        pre, post = read_rgb(rec.pre_image), read_rgb(rec.post_image)
        h, w = pre.shape[:2]
        _, buildings = parse_label_file(rec.pre_label)  # footprints from the PRE image: intact buildings
        mask = rasterize([b.polygon for b in buildings], h, w)
        out_dir = Path(p["tiles_dir"]) / rec.event
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in tile_starts(h, size):
            for c in tile_starts(w, size):
                m = mask[r:r + size, c:c + size]
                if m.max() == 0 and rng.random() > keep_empty:
                    continue  # drop most empty tiles so background does not swamp training
                name = f"{rec.subset}_{rec.event}_{rec.tile}_r{r}_c{c}"
                paths = {k: out_dir / f"{name}_{k}.png" for k in ("pre", "post", "mask")}
                write_rgb(paths["pre"], pre[r:r + size, c:c + size])
                write_rgb(paths["post"], post[r:r + size, c:c + size])
                cv2.imwrite(str(paths["mask"]), m)
                rows.append({"tile_id": name, "pair_id": rec.pair_id, "event": rec.event,
                             "building_fraction": float(m.mean()), **{k: v.as_posix() for k, v in paths.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(Path(p["manifests_dir"]) / "seg_tiles.csv", index=False)
    print(f"Wrote {len(df)} tiles; mean building fraction {df['building_fraction'].mean():.3f}")


if __name__ == "__main__":
    main()
