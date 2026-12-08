"""Blind-spot shadow ray-casting, lane-side corner C selection, and T3 interval speed gate."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from pocs.common.contracts import ShadowPolygon
from pocs.poc_02_geometry.footprint import point_in_polygon


def compute_blind_shadow(
    obstacle_id: int,
    footprint_bev: Optional[np.ndarray],
    max_range: float = 30.0,
) -> Optional[ShadowPolygon]:
    """Cast tangent rays from ego (0,0) to obstacle footprint and extract lane-side corner C."""
    if footprint_bev is None:
        return None
    verts = np.asarray(footprint_bev, dtype=np.float64)
    if len(verts) < 3:
        return None
    if np.all(verts[:, 1] <= 0.1):
        return None
    if point_in_polygon((0.0, 0.0), verts):
        return None

    bearings = np.arctan2(verts[:, 0], np.maximum(verts[:, 1], 1e-4))
    idx_left = int(np.argmin(bearings))
    idx_right = int(np.argmax(bearings))

    v_left = verts[idx_left]
    v_right = verts[idx_right]

    norm_l = float(np.hypot(v_left[0], v_left[1]))
    norm_r = float(np.hypot(v_right[0], v_right[1]))
    if norm_l < 1e-4 or norm_r < 1e-4:
        return None

    p_left_far = v_left + (v_left / norm_l) * float(max_range)
    p_right_far = v_right + (v_right / norm_r) * float(max_range)

    # Ensure CCW vertex order before extracting the back-facing chain from idx_right to idx_left
    signed = 0.5 * float(
        np.dot(verts[:, 0], np.roll(verts[:, 1], -1))
        - np.dot(verts[:, 1], np.roll(verts[:, 0], -1))
    )
    if signed < 0.0:
        verts = verts[::-1].copy()
        bearings = np.arctan2(verts[:, 0], np.maximum(verts[:, 1], 1e-4))
        idx_left = int(np.argmin(bearings))
        idx_right = int(np.argmax(bearings))
        v_left = verts[idx_left]
        v_right = verts[idx_right]

    n = len(verts)
    back_intermediate: List[np.ndarray] = []
    cur = (idx_right + 1) % n
    steps = 0
    while cur != idx_left and steps < n:
        back_intermediate.append(verts[cur])
        cur = (cur + 1) % n
        steps += 1

    shadow_pts: List[np.ndarray] = [v_left, p_left_far, p_right_far, v_right] + back_intermediate
    shadow_bev = np.array(shadow_pts, dtype=np.float64)

    x_center = float(np.mean(verts[:, 0]))
    if x_center > 0.0:
        corner_c = v_left
    elif x_center < 0.0:
        corner_c = v_right
    else:
        corner_c = v_left if abs(v_left[0]) <= abs(v_right[0]) else v_right

    return ShadowPolygon(
        obstacle_id=int(obstacle_id),
        shadow_bev=shadow_bev,
        corner_C_bev=(float(corner_c[0]), float(corner_c[1])),
        left_ray_end=(float(p_left_far[0]), float(p_left_far[1])),
        right_ray_end=(float(p_right_far[0]), float(p_right_far[1])),
        sector_2d_px=None,
    )


def compute_degraded_2d_sector(
    obstacle_id: int,
    bbox_px: np.ndarray,
    img_w: int,
    img_h: int,
    horizon_ratio: float = 0.45,
) -> ShadowPolygon:
    """Fallback 2D pixel blind-sector polygon when camera calibration is missing (docs/03 Sec 5.6)."""
    x1, _, x2, y2 = map(float, bbox_px)
    ox, oy = 0.5 * float(img_w), float(img_h)
    y_hor = float(img_h) * float(horizon_ratio)

    def _extend_to_horizon(px: float, py: float) -> Tuple[float, float]:
        dy = py - oy
        if abs(dy) < 1.0 or py <= y_hor:
            return (px, min(py, y_hor))
        t = (y_hor - oy) / dy
        t = max(1.0, min(t, 4.0))
        return (ox + t * (px - ox), oy + t * (py - oy))

    p1_far = _extend_to_horizon(x1, y2)
    p2_far = _extend_to_horizon(x2, y2)
    sector_2d = np.array(
        [
            [x1, y2],
            [p1_far[0], p1_far[1]],
            [p2_far[0], p2_far[1]],
            [x2, y2],
        ],
        dtype=np.float64,
    )
    return ShadowPolygon(
        obstacle_id=int(obstacle_id),
        shadow_bev=None,
        corner_C_bev=None,
        left_ray_end=None,
        right_ray_end=None,
        sector_2d_px=sector_2d,
    )


def evaluate_t3_interval_gate(
    corner_C_bev: Optional[Tuple[float, float]],
    v_ego: Optional[float],
    corridor_half_total: float = 1.2,
    vehicle_eff_len: float = 5.5,
    v_walk: float = 0.8,
    v_mid_min: float = 1.0,
    v_typ: float = 1.3,
    v_mid_max: float = 2.5,
    v_max: float = 4.0,
    t_ego_max: float = 2.5,
) -> Dict[str, object]:
    """Evaluate T3 blind-spot emergent risk using bidirectional speed interval gate (docs/03 Sec 5.3)."""
    empty: Dict[str, object] = {
        "hypo_level": "none",
        "v_req": None,
        "v_range": None,
        "intersection": None,
        "d_lateral": None,
        "t_ego": None,
        "h_ego": None,
    }
    if v_ego is None or v_ego <= 0.1 or corner_C_bev is None:
        return empty

    x_c, y_c = float(corner_C_bev[0]), float(corner_C_bev[1])
    if y_c <= 0.1:
        return empty

    t_ego = y_c / float(v_ego)
    d_lateral = max(0.0, abs(x_c) - float(corridor_half_total))
    w_corr = 2.0 * float(corridor_half_total)
    h_ego = float(vehicle_eff_len) / float(v_ego)

    if t_ego > float(t_ego_max):
        res = dict(empty)
        res["t_ego"] = float(t_ego)
        res["d_lateral"] = float(d_lateral)
        res["h_ego"] = float(h_ego)
        return res

    v_low = d_lateral / (t_ego + h_ego)
    v_high = (d_lateral + w_corr) / t_ego
    v_req = d_lateral / t_ego

    inter_lo = max(v_low, float(v_walk))
    inter_hi = min(v_high, float(v_max))
    if inter_lo > inter_hi:
        hypo_level = "none"
        intersection: Optional[Tuple[float, float]] = None
    else:
        intersection = (float(inter_lo), float(inter_hi))
        if inter_lo <= float(v_typ) <= inter_hi:
            hypo_level = "high"
        elif max(inter_lo, float(v_mid_min)) <= min(inter_hi, float(v_mid_max)):
            hypo_level = "mid"
        else:
            hypo_level = "low"

    return {
        "hypo_level": hypo_level,
        "v_req": float(v_req),
        "v_range": (float(v_low), float(v_high)),
        "intersection": intersection,
        "d_lateral": float(d_lateral),
        "t_ego": float(t_ego),
        "h_ego": float(h_ego),
    }


def evaluate_t3_single_point(
    corner_C_bev: Optional[Tuple[float, float]],
    v_ego: Optional[float],
    corridor_half_total: float = 1.2,
    v_walk: float = 0.8,
    v_mid_min: float = 1.0,
    v_typ: float = 1.3,
    v_mid_max: float = 2.5,
    v_max: float = 4.0,
    t_ego_max: float = 2.5,
) -> str:
    """Legacy single-point speed gate baseline for D4/D6 ablation comparison."""
    if v_ego is None or v_ego <= 0.1 or corner_C_bev is None:
        return "none"
    x_c, y_c = float(corner_C_bev[0]), float(corner_C_bev[1])
    if y_c <= 0.1:
        return "none"
    t_ego = y_c / float(v_ego)
    if t_ego > float(t_ego_max):
        return "none"
    d_lateral = max(0.0, abs(x_c) - float(corridor_half_total))
    v_req = d_lateral / t_ego
    if v_req < v_walk or v_req > v_max:
        return "none"
    if abs(v_req - v_typ) <= 0.3:
        return "high"
    if v_mid_min <= v_req <= v_mid_max:
        return "mid"
    return "low"
