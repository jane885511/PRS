"""Module 3 PoC: Pinhole IPM geometry and 2.5D obstacle footprints."""

from pocs.poc_02_geometry.footprint import (
    clip_convex_polygon,
    estimate_footprint_bev,
    point_in_polygon,
    polygon_area,
    polygon_iou,
    ray_segment_intersection,
)
from pocs.poc_02_geometry.ipm import CLASS_SIZE_PRIORS, PinholeIPM

__all__ = [
    "CLASS_SIZE_PRIORS",
    "PinholeIPM",
    "clip_convex_polygon",
    "estimate_footprint_bev",
    "point_in_polygon",
    "polygon_area",
    "polygon_iou",
    "ray_segment_intersection",
]
