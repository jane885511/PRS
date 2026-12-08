"""Pure-Python 3D city renderer with near-plane clipping, minimap, and driving gauge."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pocs.common.contracts import CameraCalibration, FrameContext
from pocs.poc_00_city_drive.city_world import (
    AVENUE_CENTERS,
    ROAD_HALF_WIDTH,
    SIDEWALK_OUTER,
    WORLD_HALF_EXTENT,
    CityBuilding,
    CityObstacle,
    CityPedestrian,
    CityWorld,
    world_to_ego,
    world_xy_to_ego,
)
from pocs.poc_00_sim3d.renderer import (
    COLOR_CENTER,
    COLOR_LEFT,
    COLOR_RIGHT,
    LIMBS,
    render_dual_pane_hud,
)
from pocs.poc_02_geometry.ipm import PinholeIPM

_KEY_LEFT = {1, 3, 5, 7, 9, 11, 13, 15}
_KEY_RIGHT = {2, 4, 6, 8, 10, 12, 14, 16}


def clip_poly_near_plane(pts_cam: np.ndarray, z_near: float = 0.5) -> np.ndarray:
    """Sutherland-Hodgman clip of a 3D camera-frame polygon against ``z_c >= z_near``."""
    pts = np.asarray(pts_cam, dtype=np.float64)
    n = len(pts)
    if n < 3:
        return np.empty((0, 3), dtype=np.float64)

    out: List[np.ndarray] = []
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        a_in = a[2] >= z_near
        b_in = b[2] >= z_near
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            t = (z_near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
        elif not a_in and b_in:
            t = (z_near - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
            out.append(b)
    if len(out) < 3:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(out)


def project_clipped_poly(
    pts_ego: np.ndarray,
    ipm: PinholeIPM,
    z_near: float = 0.5,
) -> Optional[np.ndarray]:
    """Clip an ego-frame polygon at ``z_c >= z_near`` and project to ``(M, 2)`` int32 pixels."""
    pts_cam = (np.asarray(pts_ego, dtype=np.float64) - ipm.cam_origin_veh) @ ipm.R_veh_to_cam.T
    clipped_cam = clip_poly_near_plane(pts_cam, z_near=z_near)
    if len(clipped_cam) < 3:
        return None
    pts_veh_clipped = clipped_cam @ ipm.R_cam_to_veh.T + ipm.cam_origin_veh
    uv, valid = ipm.project_points_3d_to_pixel(pts_veh_clipped)
    if not np.all(valid):
        return None
    return np.round(uv).astype(np.int32)


def _draw_poly_ego(
    canvas: np.ndarray,
    pts_world: np.ndarray,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    ipm: PinholeIPM,
    color_bgr: Tuple[int, int, int],
    edge_bgr: Optional[Tuple[int, int, int]] = None,
) -> None:
    pts_ego = world_to_ego(pts_world, ego_x, ego_y, ego_yaw)
    poly = project_clipped_poly(pts_ego, ipm, z_near=0.5)
    if poly is None:
        return
    cv2.fillConvexPoly(canvas, poly, color_bgr, lineType=cv2.LINE_AA)
    if edge_bgr is not None:
        cv2.polylines(canvas, [poly], True, edge_bgr, 1, cv2.LINE_AA)


def _render_ground_grid(
    canvas: np.ndarray,
    world: CityWorld,
    ipm: PinholeIPM,
    calib: CameraCalibration,
) -> None:
    w, h = calib.width, calib.height
    ex, ey, eyaw = world.ego.x, world.ego.y, world.ego.yaw

    # Sky gradient
    horizon_v = int(max(20, min(h - 40, calib.cy - calib.fy * math.tan(calib.pitch_rad))))
    ys = np.linspace(0.0, 1.0, max(horizon_v, 1), dtype=np.float32)[:, None]
    top_col = np.array([48.0, 32.0, 22.0], dtype=np.float32)
    bot_col = np.array([105.0, 82.0, 62.0], dtype=np.float32)
    sky = (top_col * (1.0 - ys) + bot_col * ys).astype(np.uint8)
    canvas[:horizon_v, :, :] = np.broadcast_to(sky[:, None, :], (horizon_v, w, 3))

    # Ground base (urban grass / park tone)
    canvas[horizon_v:, :, :] = (46, 56, 46)

    # Horizon city glow line
    cv2.line(canvas, (0, horizon_v), (w, horizon_v), (95, 88, 82), 1)

    ext = WORLD_HALF_EXTENT
    # Sidewalk ribbons (3 vertical + 3 horizontal strips)
    for c in AVENUE_CENTERS:
        _draw_poly_ego(
            canvas,
            np.array(
                [
                    [c - SIDEWALK_OUTER, -ext, 0.0],
                    [c + SIDEWALK_OUTER, -ext, 0.0],
                    [c + SIDEWALK_OUTER, ext, 0.0],
                    [c - SIDEWALK_OUTER, ext, 0.0],
                ],
                dtype=np.float64,
            ),
            ex, ey, eyaw, ipm, (88, 92, 98),
        )
        _draw_poly_ego(
            canvas,
            np.array(
                [
                    [-ext, c - SIDEWALK_OUTER, 0.0],
                    [ext, c - SIDEWALK_OUTER, 0.0],
                    [ext, c + SIDEWALK_OUTER, 0.0],
                    [-ext, c + SIDEWALK_OUTER, 0.0],
                ],
                dtype=np.float64,
            ),
            ex, ey, eyaw, ipm, (88, 92, 98),
        )

    # Asphalt road ribbons
    for c in AVENUE_CENTERS:
        _draw_poly_ego(
            canvas,
            np.array(
                [
                    [c - ROAD_HALF_WIDTH, -ext, 0.0],
                    [c + ROAD_HALF_WIDTH, -ext, 0.0],
                    [c + ROAD_HALF_WIDTH, ext, 0.0],
                    [c - ROAD_HALF_WIDTH, ext, 0.0],
                ],
                dtype=np.float64,
            ),
            ex, ey, eyaw, ipm, (50, 52, 56),
        )
        _draw_poly_ego(
            canvas,
            np.array(
                [
                    [-ext, c - ROAD_HALF_WIDTH, 0.0],
                    [ext, c - ROAD_HALF_WIDTH, 0.0],
                    [ext, c + ROAD_HALF_WIDTH, 0.0],
                    [-ext, c + ROAD_HALF_WIDTH, 0.0],
                ],
                dtype=np.float64,
            ),
            ex, ey, eyaw, ipm, (50, 52, 56),
        )

    # Center lane dividers between intersections (yellow center strip)
    road_segments = [(-74.0, -52.5), (-37.5, -7.5), (7.5, 37.5), (52.5, 74.0)]
    for c in AVENUE_CENTERS:
        for s0, s1 in road_segments:
            mid = 0.5 * (s0 + s1)
            if math.hypot(c - ex, mid - ey) < 95.0:
                _draw_poly_ego(
                    canvas,
                    np.array(
                        [[c - 0.10, s0, 0.0], [c + 0.10, s0, 0.0], [c + 0.10, s1, 0.0], [c - 0.10, s1, 0.0]],
                        dtype=np.float64,
                    ),
                    ex, ey, eyaw, ipm, (55, 190, 225),
                )
            if math.hypot(mid - ex, c - ey) < 95.0:
                _draw_poly_ego(
                    canvas,
                    np.array(
                        [[s0, c - 0.10, 0.0], [s1, c - 0.10, 0.0], [s1, c + 0.10, 0.0], [s0, c + 0.10, 0.0]],
                        dtype=np.float64,
                    ),
                    ex, ey, eyaw, ipm, (55, 190, 225),
                )

    # Zebra crosswalk stripes at nearby intersections
    stripe_offsets = np.linspace(-3.8, 3.8, 5)
    for ix in AVENUE_CENTERS:
        for iy in AVENUE_CENTERS:
            if math.hypot(ix - ex, iy - ey) > 78.0:
                continue
            # North & South crosswalks across North-South avenue
            for sign_y in (-1.0, 1.0):
                cy_cw = iy + sign_y * 6.2
                for sx in stripe_offsets:
                    _draw_poly_ego(
                        canvas,
                        np.array(
                            [
                                [ix + sx - 0.35, cy_cw - 0.95, 0.0],
                                [ix + sx + 0.35, cy_cw - 0.95, 0.0],
                                [ix + sx + 0.35, cy_cw + 0.95, 0.0],
                                [ix + sx - 0.35, cy_cw + 0.95, 0.0],
                            ],
                            dtype=np.float64,
                        ),
                        ex, ey, eyaw, ipm, (210, 214, 218),
                    )
            # East & West crosswalks across East-West avenue
            for sign_x in (-1.0, 1.0):
                cx_cw = ix + sign_x * 6.2
                for sy in stripe_offsets:
                    _draw_poly_ego(
                        canvas,
                        np.array(
                            [
                                [cx_cw - 0.95, iy + sy - 0.35, 0.0],
                                [cx_cw + 0.95, iy + sy - 0.35, 0.0],
                                [cx_cw + 0.95, iy + sy + 0.35, 0.0],
                                [cx_cw - 0.95, iy + sy + 0.35, 0.0],
                            ],
                            dtype=np.float64,
                        ),
                        ex, ey, eyaw, ipm, (210, 214, 218),
                    )


def _draw_building(
    canvas: np.ndarray,
    bld: CityBuilding,
    world: CityWorld,
    ipm: PinholeIPM,
) -> None:
    corners_w = bld.corners_3d_world()
    corners_e = world_to_ego(corners_w, world.ego.x, world.ego.y, world.ego.yaw)
    if np.all(corners_e[:, 1] < 0.3):
        return

    # 4 vertical wall faces with outward normal tests + directional shading
    ex_w, ey_w = world.ego.x, world.ego.y
    bx_mid, by_mid = bld.center_world()
    # Select the 2 faces visible from camera world position
    cam_wx = ex_w + float(ipm.cam_origin_veh[0]) * math.cos(world.ego.yaw) + float(ipm.cam_origin_veh[1]) * math.sin(world.ego.yaw)
    cam_wy = ey_w - float(ipm.cam_origin_veh[0]) * math.sin(world.ego.yaw) + float(ipm.cam_origin_veh[1]) * math.cos(world.ego.yaw)

    base = np.array(bld.color_bgr, dtype=np.float64)
    wall_defs = [
        # (indices, is_visible, shade, edge_col)
        ((0, 1, 5, 4), cam_wy < bld.y_min, 0.95),  # South wall
        ((1, 2, 6, 5), cam_wx > bld.x_max, 0.78),  # East wall
        ((2, 3, 7, 6), cam_wy > bld.y_max, 0.85),  # North wall
        ((3, 0, 4, 7), cam_wx < bld.x_min, 0.70),  # West wall
    ]

    for idxs, vis, shade in wall_defs:
        if not vis:
            continue
        face_ego = corners_e[list(idxs)]
        poly = project_clipped_poly(face_ego, ipm, z_near=0.5)
        if poly is None:
            continue
        col = tuple(int(max(18, min(240, c * shade))) for c in base)
        cv2.fillConvexPoly(canvas, poly, col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, (36, 40, 46), 1, cv2.LINE_AA)

        # Horizontal architectural window strips
        if math.hypot(bx_mid - ex_w, by_mid - ey_w) < 88.0:
            p0 = corners_w[idxs[0]]
            p1 = corners_w[idxs[1]]
            for floor_z in (3.2, 6.4, 9.6, 12.8, 16.0, 19.2):
                if floor_z + 1.1 >= bld.height:
                    break
                strip_w = np.array(
                    [
                        [p0[0], p0[1], floor_z],
                        [p1[0], p1[1], floor_z],
                        [p1[0], p1[1], floor_z + 1.0],
                        [p0[0], p0[1], floor_z + 1.0],
                    ],
                    dtype=np.float64,
                )
                strip_e = world_to_ego(strip_w, ex_w, ey_w, world.ego.yaw)
                spoly = project_clipped_poly(strip_e, ipm, z_near=0.5)
                if spoly is not None:
                    win_col = tuple(int(c * (0.72 if shade < 0.82 else 0.88)) for c in bld.accent_bgr)
                    cv2.fillConvexPoly(canvas, spoly, win_col, lineType=cv2.LINE_AA)


def _draw_obstacle(
    canvas: np.ndarray,
    obs: CityObstacle,
    world: CityWorld,
    ipm: PinholeIPM,
) -> None:
    corners_e = obs.corners_3d_ego(world.ego.x, world.ego.y, world.ego.yaw)
    if np.all(corners_e[:, 1] < 0.3):
        return

    base = np.array(obs.color_bgr, dtype=np.float64)
    cam_pos = ipm.cam_origin_veh
    faces = [
        ((0, 1, 5, 4), 0.72, True),   # rear face (taillights)
        ((1, 2, 6, 5), 0.82, False),  # right side
        ((2, 3, 7, 6), 0.90, False),  # front face
        ((3, 0, 4, 7), 0.78, False),  # left side
        ((4, 5, 6, 7), 1.08, False),  # roof
    ]
    # Sort faces back-to-front by distance from camera in vehicle space
    ordered = sorted(
        faces,
        key=lambda f: float(np.linalg.norm(np.mean(corners_e[list(f[0])], axis=0) - cam_pos)),
        reverse=True,
    )
    for idxs, shade, is_rear in ordered:
        poly = project_clipped_poly(corners_e[list(idxs)], ipm, z_near=0.5)
        if poly is None:
            continue
        col = tuple(int(max(20, min(245, c * shade))) for c in base)
        cv2.fillConvexPoly(canvas, poly, col, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [poly], True, (24, 28, 34), 1, cv2.LINE_AA)
        if is_rear and len(poly) == 4:
            # Subtle red taillights on lower rear strip
            p_bl, p_br, p_tr, p_tl = poly[0], poly[1], poly[2], poly[3]
            for frac in (0.14, 0.86):
                lx = int(p_bl[0] * (1.0 - frac) + p_br[0] * frac)
                ly = int((p_bl[1] * 0.65 + p_tl[1] * 0.35))
                if 0 <= lx < canvas.shape[1] and 0 <= ly < canvas.shape[0]:
                    cv2.circle(canvas, (lx, ly), 3, (50, 50, 235), -1, cv2.LINE_AA)


def _draw_pedestrian(
    canvas: np.ndarray,
    ped: CityPedestrian,
    world: CityWorld,
    ipm: PinholeIPM,
    calib: CameraCalibration,
) -> None:
    kps3 = ped.skeleton_3d_ego(world.ego.x, world.ego.y, world.ego.yaw)
    uv, valid = ipm.project_points_3d_to_pixel(kps3)
    if not np.any(valid):
        return

    # Torso filled quad if visible
    torso_ids = [5, 6, 12, 11]
    if all(valid[i] for i in torso_ids):
        poly = np.round(uv[torso_ids]).astype(np.int32)
        cv2.fillConvexPoly(canvas, poly, ped.jacket_bgr, lineType=cv2.LINE_AA)

    for a, b in LIMBS:
        if not (valid[a] and valid[b]):
            continue
        p1 = tuple(np.round(uv[a]).astype(int))
        p2 = tuple(np.round(uv[b]).astype(int))
        if a in _KEY_LEFT and b in _KEY_LEFT:
            col = COLOR_LEFT
        elif a in _KEY_RIGHT and b in _KEY_RIGHT:
            col = COLOR_RIGHT
        else:
            col = COLOR_CENTER
        thick = 3 if (a in (5, 6, 11, 12) and b in (5, 6, 11, 12, 13, 14)) else 2
        cv2.line(canvas, p1, p2, col, thick, cv2.LINE_AA)

    # Head circle
    if valid[0] and kps3[0, 1] > 0.5:
        head_r = max(3, int(round(0.11 * calib.fy / kps3[0, 1])))
        head_pt = (int(round(uv[0, 0])), int(round(uv[0, 1]) - head_r // 3))
        cv2.circle(canvas, head_pt, head_r, (200, 215, 235), -1, cv2.LINE_AA)
        cv2.circle(canvas, head_pt, head_r, (35, 40, 48), 1, cv2.LINE_AA)


def render_city_frame(world: CityWorld, calib: CameraCalibration) -> np.ndarray:
    """Render the simulated 3D city dashboard camera frame in BGR (height x width x 3)."""
    canvas = np.zeros((calib.height, calib.width, 3), dtype=np.uint8)
    ipm = PinholeIPM(calib)

    _render_ground_grid(canvas, world, ipm, calib)

    # Back-to-front depth sort of all buildings, vehicles, and pedestrians within sight
    ex, ey, eyaw = world.ego.x, world.ego.y, world.ego.yaw
    draw_queue: List[Tuple[float, str, object]] = []

    for bld in world.buildings:
        cx_w, cy_w = bld.center_world()
        cx_e, cy_e = world_xy_to_ego(cx_w, cy_w, ex, ey, eyaw)
        if cy_e < -22.0:
            continue
        dist = math.hypot(cx_w - ex, cy_w - ey)
        if dist < 115.0:
            draw_queue.append((dist, "bld", bld))

    for obs in world.obstacles:
        cx_e, cy_e = obs.center_ego(ex, ey, eyaw)
        if cy_e < -5.0:
            continue
        dist = math.hypot(obs.x - ex, obs.y - ey)
        if dist < 90.0:
            draw_queue.append((dist, "obs", obs))

    for ped in world.pedestrians:
        _, py_e = world_xy_to_ego(ped.x, ped.y, ex, ey, eyaw)
        if py_e < 0.4:
            continue
        dist = math.hypot(ped.x - ex, ped.y - ey)
        if dist < 72.0:
            draw_queue.append((dist, "ped", ped))

    draw_queue.sort(key=lambda item: item[0], reverse=True)
    for _, kind, obj in draw_queue:
        if kind == "bld":
            _draw_building(canvas, obj, world, ipm)  # type: ignore[arg-type]
        elif kind == "obs":
            _draw_obstacle(canvas, obj, world, ipm)  # type: ignore[arg-type]
        else:
            _draw_pedestrian(canvas, obj, world, ipm, calib)  # type: ignore[arg-type]

    return canvas


def _draw_city_minimap(
    hud: np.ndarray,
    world: CityWorld,
    ctx: FrameContext,
    top_x: int = 812,
    top_y: int = 40,
    size: int = 136,
) -> None:
    """Draw a compact overhead city grid minimap in the top-right corner of the camera pane."""
    overlay = hud.copy()
    cv2.rectangle(overlay, (top_x, top_y), (top_x + size, top_y + size), (16, 20, 26), -1)
    cv2.addWeighted(overlay, 0.80, hud, 0.20, 0.0, hud)
    cv2.rectangle(hud, (top_x, top_y), (top_x + size, top_y + size), (75, 92, 110), 1)

    pad = 8
    inner = size - 2 * pad
    scale = inner / (2.0 * WORLD_HALF_EXTENT)

    def w2m(wx: float, wy: float) -> Tuple[int, int]:
        mx = int(round(top_x + pad + (wx + WORLD_HALF_EXTENT) * scale))
        my = int(round(top_y + pad + (WORLD_HALF_EXTENT - wy) * scale))
        return mx, my

    # Roads
    road_px = max(4, int(round(ROAD_HALF_WIDTH * 2.0 * scale)))
    for c in AVENUE_CENTERS:
        px, _ = w2m(c, 0.0)
        _, py = w2m(0.0, c)
        cv2.line(hud, (px, top_y + pad), (px, top_y + size - pad), (58, 62, 68), road_px)
        cv2.line(hud, (top_x + pad, py), (top_x + size - pad, py), (58, 62, 68), road_px)

    # Buildings
    for bld in world.buildings:
        p1 = w2m(bld.x_min, bld.y_max)
        p2 = w2m(bld.x_max, bld.y_min)
        cv2.rectangle(hud, p1, p2, (74, 82, 92), -1)

    # Obstacles
    for obs in world.obstacles:
        ox, oy = w2m(obs.x, obs.y)
        col = (180, 155, 85) if obs.speed > 0.0 else (120, 130, 145)
        cv2.circle(hud, (ox, oy), 2, col, -1)

    # Pedestrians
    any_alert = ctx.risk.global_tier in ("T1", "T2", "T3")
    for ped in world.pedestrians:
        px, py = w2m(ped.x, ped.y)
        if ped.mode == "ghost_peek" and (ped.triggered or any_alert):
            pcol = (60, 75, 255)
        elif ped.mode == "crosswalk":
            pcol = (60, 215, 255)
        else:
            pcol = (145, 215, 165)
        cv2.circle(hud, (px, py), 2, pcol, -1)

    # Ego arrow
    ex, ey = w2m(world.ego.x, world.ego.y)
    fx = math.sin(world.ego.yaw)
    fy = math.cos(world.ego.yaw)
    tip = (int(round(ex + fx * 7)), int(round(ey - fy * 7)))
    left = (int(round(ex - fx * 4 - fy * 4)), int(round(ey + fy * 4 - fx * 4)))
    right = (int(round(ex - fx * 4 + fy * 4)), int(round(ey + fy * 4 + fx * 4)))
    cv2.fillConvexPoly(hud, np.array([tip, left, right], dtype=np.int32), (255, 225, 65), cv2.LINE_AA)

    cv2.putText(
        hud,
        "MAP [M]",
        (top_x + 5, top_y + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (215, 225, 235),
        1,
        cv2.LINE_AA,
    )


def _draw_driving_gauge(
    hud: np.ndarray,
    world: CityWorld,
    brake_active: bool,
    autopilot: bool,
) -> None:
    """Draw bottom-left driving speed, steering bar, heading, and hotkeys on camera pane."""
    gx, gy, gw, gh = 12, 420, 272, 82
    overlay = hud.copy()
    cv2.rectangle(overlay, (gx, gy), (gx + gw, gy + gh), (14, 18, 24), -1)
    cv2.addWeighted(overlay, 0.78, hud, 0.22, 0.0, hud)
    cv2.rectangle(hud, (gx, gy), (gx + gw, gy + gh), (75, 92, 110), 1)

    kmh = abs(world.ego.speed) * 3.6
    sign_txt = "R " if world.ego.speed < -0.1 else ""
    cv2.putText(
        hud,
        f"{sign_txt}{kmh:4.1f} km/h  ({world.ego.speed:+.1f} m/s)",
        (gx + 10, gy + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )

    heading_deg = (math.degrees(world.ego.yaw) + 360.0) % 360.0
    mode_tag = "AUTO" if autopilot else ("BRAKE" if brake_active else "DRIVE")
    mode_col = (70, 90, 255) if brake_active else ((80, 220, 140) if not autopilot else (245, 195, 65))
    cv2.putText(
        hud,
        f"HDG {heading_deg:3.0f}deg  ({world.ego.x:+.0f},{world.ego.y:+.0f}) [{mode_tag}]",
        (gx + 10, gy + 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        mode_col,
        1,
        cv2.LINE_AA,
    )

    # Steering bar (-max_steer .. +max_steer)
    bar_x0, bar_x1, bar_y = gx + 12, gx + 150, gy + 58
    bar_mid = (bar_x0 + bar_x1) // 2
    cv2.line(hud, (bar_x0, bar_y), (bar_x1, bar_y), (85, 95, 108), 3)
    cv2.line(hud, (bar_mid, bar_y - 5), (bar_mid, bar_y + 5), (150, 160, 175), 1)
    steer_norm = world.ego.steer_angle / max(world.ego.max_steer, 1e-4)
    knob_x = int(round(bar_mid + steer_norm * 0.5 * (bar_x1 - bar_x0)))
    cv2.circle(hud, (knob_x, bar_y), 5, (0, 225, 255), -1, cv2.LINE_AA)
    cv2.putText(
        hud,
        f"STR {math.degrees(world.ego.steer_angle):+3.0f}deg",
        (bar_x1 + 10, bar_y + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (195, 205, 215),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        hud,
        "WASD/Arrows:Drive  Space:Brake  G:GhostPeek",
        (gx + 8, gy + 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        (165, 185, 205),
        1,
        cv2.LINE_AA,
    )


def render_city_hud(
    ctx: FrameContext,
    world: CityWorld,
    metrics_snapshot: Optional[Dict[str, float]] = None,
    show_world_state: bool = True,
    show_minimap: bool = True,
    brake_active: bool = False,
    autopilot: bool = False,
) -> np.ndarray:
    """Compose the dual-pane HUD + BEV + WorldState with city minimap and driving gauge."""
    hud = render_dual_pane_hud(
        ctx,
        metrics_snapshot=metrics_snapshot,
        show_world_state=show_world_state,
    )
    if show_minimap:
        _draw_city_minimap(hud, world, ctx)
    _draw_driving_gauge(hud, world, brake_active=brake_active, autopilot=autopilot)
    return hud
