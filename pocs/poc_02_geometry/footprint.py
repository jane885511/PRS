"""2.5D obstacle BEV footprint reconstruction and pure-NumPy 2D polygon geometry utilities."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from pocs.poc_02_geometry.ipm import CLASS_SIZE_PRIORS, PinholeIPM


def polygon_area(poly: np.ndarray) -> float:
    """Compute unsigned area of a 2D polygon using the shoelace formula."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _is_inside_edge(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Return True if pt is on the left (interior) side of directed CCW edge a -> b."""
    return float((b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])) >= -1e-9


def _line_intersection(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute intersection point of line p1-p2 with line a-b."""
    dc = a - b
    dp = p1 - p2
    n1 = float(a[0] * b[1] - a[1] * b[0])
    n2 = float(p1[0] * p2[1] - p1[1] * p2[0])
    denom = float(dc[0] * dp[1] - dc[1] * dp[0])
    if abs(denom) < 1e-12:
        return 0.5 * (p1 + p2)
    x = (n1 * dp[0] - n2 * dc[0]) / denom
    y = (n1 * dp[1] - n2 * dc[1]) / denom
    return np.array([x, y], dtype=np.float64)


def _ensure_ccw(poly: np.ndarray) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 3:
        return pts
    signed = 0.5 * float(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))
    return pts if signed >= 0.0 else pts[::-1].copy()


def clip_convex_polygon(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    """Clip convex subject polygon against convex clipper polygon (Sutherland-Hodgman)."""
    output = _ensure_ccw(subject)
    clip = _ensure_ccw(clipper)
    if len(output) < 3 or len(clip) < 3:
        return np.zeros((0, 2), dtype=np.float64)

    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        input_list = output
        if len(input_list) == 0:
            break
        new_pts = []
        s = input_list[-1]
        for e in input_list:
            if _is_inside_edge(e, a, b):
                if not _is_inside_edge(s, a, b):
                    new_pts.append(_line_intersection(s, e, a, b))
                new_pts.append(e)
            elif _is_inside_edge(s, a, b):
                new_pts.append(_line_intersection(s, e, a, b))
            s = e
        output = np.array(new_pts, dtype=np.float64) if new_pts else np.zeros((0, 2), dtype=np.float64)
    return output


def polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Compute exact Intersection-over-Union of two convex 2D polygons."""
    area_a = polygon_area(poly_a)
    area_b = polygon_area(poly_b)
    if area_a <= 1e-12 or area_b <= 1e-12:
        return 0.0
    inter = clip_convex_polygon(poly_a, poly_b)
    inter_area = polygon_area(inter)
    union_area = area_a + area_b - inter_area
    if union_area <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, inter_area / union_area)))


def point_in_polygon(pt: Sequence[float], poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon check (inclusive of boundary tolerance)."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 3:
        return False
    px, py = float(pt[0]), float(pt[1])
    inside = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        # Boundary segment check
        dx, dy = x2 - x1, y2 - y1
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq > 1e-12:
            t = ((px - x1) * dx + (py - y1) * dy) / seg_len_sq
            if 0.0 <= t <= 1.0:
                proj_x = x1 + t * dx
                proj_y = y1 + t * dy
                if (px - proj_x) ** 2 + (py - proj_y) ** 2 <= 1e-8:
                    return True
        if (y1 > py) != (y2 > py):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_intersect:
                inside = not inside
    return inside


def ray_segment_intersection(
    ray_origin: Sequence[float],
    ray_dir: Sequence[float],
    seg_a: Sequence[float],
    seg_b: Sequence[float],
) -> Optional[Tuple[float, np.ndarray]]:
    """Intersect ray R(t)=O+t*D (t>=0) with segment A+u*(B-A) (u in [0, 1])."""
    ox, oy = float(ray_origin[0]), float(ray_origin[1])
    dx, dy = float(ray_dir[0]), float(ray_dir[1])
    ax, ay = float(seg_a[0]), float(seg_a[1])
    bx, by = float(seg_b[0]), float(seg_b[1])

    sx, sy = bx - ax, by - ay
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-9:
        return None
    qpx, qpy = ax - ox, ay - oy
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if t >= -1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
        t_clamped = max(0.0, t)
        pt = np.array([ox + t_clamped * dx, oy + t_clamped * dy], dtype=np.float64)
        return float(t_clamped), pt
    return None


def estimate_footprint_bev(
    ipm: PinholeIPM,
    bbox_px: np.ndarray,
    cls_name: str,
    diff_thresh: float = 0.20,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[float, float]], bool]:
    """Reconstruct CCW 4-vertex BEV ground footprint from 2D bbox and class size priors."""
    x1, _, x2, y2 = map(float, bbox_px)
    contact_uv = (0.5 * (x1 + x2), y2)
    fused_pt, prior_clamped = ipm.estimate_bev_with_prior(
        contact_uv=contact_uv,
        bbox_px=bbox_px,
        cls_name=cls_name,
        diff_thresh=diff_thresh,
    )
    if fused_pt is None:
        return None, None, prior_clamped

    _, y_near = fused_pt
    x_left_near = ipm.x_from_pixel_at_y(x1, y_near)
    x_right_near = ipm.x_from_pixel_at_y(x2, y_near)

    width_m, length_m, _ = CLASS_SIZE_PRIORS.get(cls_name, (1.85, 4.50, 1.50))
    clipped_right = x2 >= (ipm.calib.width - 2.0)
    clipped_left = x1 <= 2.0
    if x_left_near > 0.0 and not clipped_right:
        x_max = x_right_near
        x_min = x_max - width_m
    elif x_left_near > 0.0 and clipped_right:
        # Far-left edge (x1) projects at y_far; solve x_min at y_far for accurate lane-side X
        n1 = (x1 - ipm.calib.cx) / ipm.calib.fx
        x_min = n1 * ipm.ground_zc_for_y(y_near + length_m)
        x_max = x_min + width_m
    elif x_right_near < 0.0 and not clipped_left:
        x_min = x_left_near
        x_max = x_min + width_m
    elif x_right_near < 0.0 and clipped_left:
        n2 = (x2 - ipm.calib.cx) / ipm.calib.fx
        x_max = n2 * ipm.ground_zc_for_y(y_near + length_m)
        x_min = x_max - width_m
    else:
        x_mid = 0.5 * (x_left_near + x_right_near)
        x_min = x_mid - 0.5 * width_m
        x_max = x_mid + 0.5 * width_m

    footprint = np.array(
        [
            [x_min, y_near],
            [x_max, y_near],
            [x_max, y_near + length_m],
            [x_min, y_near + length_m],
        ],
        dtype=np.float64,
    )
    center = (0.5 * (x_min + x_max), y_near + 0.5 * length_m)
    return footprint, center, prior_clamped
