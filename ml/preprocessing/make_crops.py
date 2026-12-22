"""Cut a square pre/post crop around every labelled post-disaster building;
writes data/manifests/damage_crops.csv (with each building's lon/lat for the impact model).

Run: python -m ml.preprocessing.make_crops --config ml/configs/data.yaml
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from ml.common.config import parse_args_and_config
from ml.datasets.xbd_labels import DAMAGE_TO_IDX, parse_label_file
from ml.preprocessing.tiling import read_rgb, write_rgb


def crop_square(img: np.ndarray, cx: float, cy: float, side: int) -> np.ndarray:
    """Square crop centred on (cx, cy); parts outside the image are zero-padded."""
    h, w = img.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.zeros((side, side, img.shape[2]), dtype=img.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def main() -> None:
    cfg = parse_args_and_config("Make building crops")
    p, c = cfg["paths"], cfg["crops"]
    manifest = pd.read_csv(Path(p["manifests_dir"]) / "xbd_manifest.csv")
    rows, skipped = [], 0
    for rec in tqdm(manifest[manifest["ok"]].itertuples(), total=int(manifest["ok"].sum()), desc="crops"):
        meta, buildings = parse_label_file(rec.post_label)
        labelled = [b for b in buildings if b.damage in DAMAGE_TO_IDX]  # drops "un-classified"
        if not labelled:
            continue
        pre, post = read_rgb(rec.pre_image), read_rgb(rec.post_image)
        out_dir = Path(p["crops_dir"]) / rec.event
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, b in enumerate(labelled):
            minx, miny, maxx, maxy = b.polygon.bounds
            if min(maxx - minx, maxy - miny) < c["min_side_px"]:
                skipped += 1
                continue
            side = int(max(maxx - minx, maxy - miny) * c["context"]) + 1
            cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
            crop_id = f"{rec.subset}_{rec.event}_{rec.tile}_{i:04d}"
            for phase, img in (("pre", pre), ("post", post)):
                crop = cv2.resize(crop_square(img, cx, cy, side), (c["size"], c["size"]), interpolation=cv2.INTER_AREA)
                write_rgb(out_dir / f"{crop_id}_{phase}.png", crop)
            rows.append({"crop_id": crop_id, "pair_id": rec.pair_id, "event": rec.event,
                         "disaster_type": meta.get("disaster_type", ""), "uid": b.uid,
                         "label": DAMAGE_TO_IDX[b.damage], "label_name": b.damage,
                         "lon": b.lon, "lat": b.lat, "area_px": float(b.polygon.area),
                         "pre": (out_dir / f"{crop_id}_pre.png").as_posix(),
                         "post": (out_dir / f"{crop_id}_post.png").as_posix()})
    df = pd.DataFrame(rows)
    df.to_csv(Path(p["manifests_dir"]) / "damage_crops.csv", index=False)
    print(f"Wrote {len(df)} crops, skipped {skipped} tiny buildings")
    print(df["label_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
