"""Parse xBD file names and label JSON files.

Each label JSON lists every building twice: in pixel coordinates (features.xy) and in
longitude/latitude (features.lng_lat). Post-disaster labels carry the damage class in
properties.subtype.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from shapely import wkt

DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
DAMAGE_TO_IDX = {name: i for i, name in enumerate(DAMAGE_CLASSES)}
_NAME_RE = re.compile(r"^(?P<event>.+)_(?P<tile>\d+)_(?P<phase>pre|post)_disaster$")


@dataclass
class Building:
    uid: str
    polygon: object          # shapely polygon in pixel coordinates (x = column, y = row)
    damage: str | None       # None on pre-disaster labels; may be "un-classified"
    lon: float | None = None  # centroid from features.lng_lat, if present
    lat: float | None = None


def parse_name(path: str | Path) -> tuple[str, str, str]:
    """'hurricane-harvey_00000012_post_disaster.png' -> ('hurricane-harvey', '00000012', 'post')."""
    m = _NAME_RE.match(Path(path).stem)
    if m is None:
        raise ValueError(f"Not an xBD file name: {path}")
    return m["event"], m["tile"], m["phase"]


def _load(text: str):
    try:
        geom = wkt.loads(text)
    except Exception:
        return None
    if geom.is_empty:
        return None
    return geom if geom.is_valid else geom.buffer(0)  # buffer(0) fixes most self-intersections


def parse_label_file(path: str | Path) -> tuple[dict, list[Building]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    features = data.get("features", {})
    lonlat = {}
    for feat in features.get("lng_lat", []):
        geom = _load(feat.get("wkt", ""))
        if geom is not None:
            c = geom.centroid
            lonlat[feat.get("properties", {}).get("uid", "")] = (c.x, c.y)
    buildings = []
    for feat in features.get("xy", []):
        props = feat.get("properties", {})
        if props.get("feature_type", "building") != "building":
            continue
        geom = _load(feat.get("wkt", ""))
        if geom is None:
            continue
        uid = props.get("uid", "")
        lon, lat = lonlat.get(uid, (None, None))
        buildings.append(Building(uid, geom, props.get("subtype"), lon, lat))
    return data.get("metadata", {}), buildings
