"""Draw polygons (pixel coordinates) into a uint8 mask."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon


def rasterize(geoms, height: int, width: int) -> np.ndarray:
    """1 inside each polygon, 0 elsewhere; holes are cut back to 0."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for geom in geoms:
        polys = geom.geoms if isinstance(geom, MultiPolygon) else [geom]
        for poly in polys:
            if not isinstance(poly, Polygon) or poly.is_empty:
                continue
            cv2.fillPoly(mask, [np.round(np.asarray(poly.exterior.coords)).astype(np.int32)], 1)
            for hole in poly.interiors:
                cv2.fillPoly(mask, [np.round(np.asarray(hole.coords)).astype(np.int32)], 0)
    return mask
