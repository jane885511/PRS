"""Pure-NumPy/OpenCV 3D perspective scene + HUD + live BEV radar dual-pane renderer."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from pocs.common.contracts import (
    CameraCalibration,
    FrameContext,
    LatentPedestrian,
    ObjectRisk,
    ObstacleTrack,
    PedestrianTrackState,
    ShadowPolygon,
)
from pocs.poc_00_sim3d.scene import SimObstacle, SimPedestrian, SimWorld
from pocs.poc_02_geometry.ipm import PinholeIPM

LIMBS: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6), (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

COLOR_LEFT = (255, 160, 40)
COLOR_RIGHT = (40, 175, 255)
COLOR_CENTER = (0, 240, 255)
COLOR_WHITE = (245, 245, 245)
COLOR_YELLOW = (0, 215, 255)
COLOR_RED = (0, 0, 255)
COLOR_GREEN = (80, 220, 110)
COLOR_GRAY = (145, 145, 145)


def draw_dashed_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    """Draw a dashed axis-aligned rectangle onto img."""
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    step = dash_len + gap_len
    for a, b in edges:
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            end_pos = min(dist, pos + dash_len)
            p_start = (int(round(a[0] + ux * pos)), int(round(a[1] + uy * pos)))
            p_end = (int(round(a[0] + ux * end_pos)), int(round(a[1] + uy * end_pos)))
            cv2.line(img, p_start, p_end, color, thickness, lineType=cv2.LINE_AA)
            pos += step


def _draw_badge(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (20, 20, 20),
    font_scale: float = 0.45,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
    h_img, w_img = img.shape[:2]
    x1 = max(2, min(w_img - tw - 10, x))
    y1 = max(th + 8, min(h_img - 4, y))
    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 8, y1 + 2), bg_color, -1)
    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 8, y1 + 2), (20, 20, 20), 1)
    cv2.putText(img, text, (x1 + 4, y1 - 2), font, font_scale, text_color, 1, cv2.LINE_AA)


def render_world_frame(world: SimWorld, true_calib: CameraCalibration) -> np.ndarray:
    """Render raw 3D perspective camera image without HUD overlays."""
    w, h = true_calib.width, true_calib.height
    ipm = PinholeIPM(true_calib)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Horizon row from far forward point
    hor_pt = ipm.project_3d_to_pixel(np.array([0.0, 500.0, 500.0 * world.road_slope]))
    v_hor = int(round(hor_pt[1])) if hor_pt is not None else int(h * 0.44)
    v_hor = max(40, min(h - 40, v_hor))

    # Sky & shoulder ground gradients
    sky_rows = np.linspace(0.0, 1.0, max(1, v_hor), dtype=np.float32)[:, None]
    sky_bgr = np.zeros((v_hor, w, 3), dtype=np.uint8)
    sky_bgr[:, :, 0] = np.clip(110 + 75 * sky_rows, 0, 255).astype(np.uint8)
    sky_bgr[:, :, 1] = np.clip(75 + 90 * sky_rows, 0, 255).astype(np.uint8)
    sky_bgr[:, :, 2] = np.clip(45 + 115 * sky_rows, 0, 255).astype(np.uint8)
    canvas[:v_hor] = sky_bgr
    canvas[v_hor:] = (52, 60, 54)

    # Road asphalt polygon & sidewalks
    road_pts3 = np.array(
        [
            [-4.5, 1.5, 1.5 * world.road_slope],
            [4.5, 1.5, 1.5 * world.road_slope],
            [4.5, 90.0, 90.0 * world.road_slope],
            [-4.5, 90.0, 90.0 * world.road_slope],
        ],
        dtype=np.float64,
    )
    uv_road, ok_road = ipm.project_points_3d_to_pixel(road_pts3)
    if np.all(ok_road):
        cv2.fillPoly(canvas, [np.round(uv_road).astype(np.int32)], (66, 68, 72))

    # Curbs at X = +-4.5m and corridor guide lines at X = +-1.2m
    for x_line, color, thick in [(-4.5, (150, 155, 160), 2), (4.5, (150, 155, 160), 2), (-1.2, (80, 140, 90), 1), (1.2, (80, 140, 90), 1)]:
        p1 = ipm.project_3d_to_pixel(np.array([x_line, 2.0, 2.0 * world.road_slope]))
        p2 = ipm.project_3d_to_pixel(np.array([x_line, 70.0, 70.0 * world.road_slope]))
        if p1 is not None and p2 is not None:
            cv2.line(canvas, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), color, thick, cv2.LINE_AA)

    # Dashed center lane divider
    for y_d in range(3, 68, 5):
        p1 = ipm.project_3d_to_pixel(np.array([0.0, float(y_d), y_d * world.road_slope]))
        p2 = ipm.project_3d_to_pixel(np.array([0.0, float(y_d + 2.4), (y_d + 2.4) * world.road_slope]))
        if p1 is not None and p2 is not None:
            cv2.line(canvas, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 195, 225), 2, cv2.LINE_AA)

    # Ground distance ticks (5..30m)
    for y_m in (5, 10, 15, 20, 25, 30):
        pl = ipm.project_3d_to_pixel(np.array([-1.2, float(y_m), y_m * world.road_slope]))
        pr = ipm.project_3d_to_pixel(np.array([1.2, float(y_m), y_m * world.road_slope]))
        if pl is not None and pr is not None and 0 <= pl[1] < h:
            cv2.line(canvas, (int(pl[0]), int(pl[1])), (int(pr[0]), int(pr[1])), (95, 125, 100), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{y_m}m", (int(pl[0]) - 36, int(pl[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 185, 155), 1, cv2.LINE_AA)

    # Depth-sort obstacles & pedestrians back-to-front
    drawables: List[Tuple[float, str, object]] = []
    for obs in world.obstacles:
        _, yc = obs.center_ego(world.ego_y, world.t)
        if yc > 0.5:
            drawables.append((yc, "obs", obs))
    for ped in world.pedestrians:
        _, yp = ped.pos_ego(world.ego_y, world.t)
        if yp > 0.5:
            drawables.append((yp, "ped", ped))
    drawables.sort(key=lambda item: -item[0])

    for _, kind, obj in drawables:
        if kind == "obs":
            _draw_3d_obstacle(canvas, ipm, obj, world)  # type: ignore[arg-type]
        else:
            _draw_3d_pedestrian(canvas, ipm, obj, world)  # type: ignore[arg-type]

    if world.curb_clip_ratio > 0.0:
        # Foreground curb planter strip representing low-height bottom occlusion
        curb_h = int(round(h * 0.14))
        cv2.rectangle(canvas, (0, h - curb_h), (w, h), (72, 78, 72), -1)
        cv2.line(canvas, (0, h - curb_h), (w, h - curb_h), (120, 130, 120), 2)
        cv2.putText(canvas, "CURB OCCLUSION ZONE", (14, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 200, 190), 1, cv2.LINE_AA)

    return canvas


def _draw_3d_obstacle(
    canvas: np.ndarray,
    ipm: PinholeIPM,
    obs: SimObstacle,
    world: SimWorld,
) -> None:
    corners = obs.corners_3d_ego(world.ego_y, world.t, world.road_slope)
    uv, valid = ipm.project_points_3d_to_pixel(corners)
    if not np.all(valid):
        return
    pts = np.round(uv).astype(np.int32)
    base = np.array(obs.color_bgr, dtype=np.int32)
    top_c = tuple(int(c) for c in np.clip(base + 30, 0, 255))
    side_c = tuple(int(c) for c in np.clip(base - 20, 0, 255))
    front_c = tuple(int(c) for c in np.clip(base, 0, 255))

    # Draw visible side face depending on lateral side
    xc, _ = obs.center_ego(world.ego_y, world.t)
    if xc >= 0.0:
        cv2.fillPoly(canvas, [pts[[0, 3, 7, 4]]], side_c)
    else:
        cv2.fillPoly(canvas, [pts[[1, 2, 6, 5]]], side_c)
    # Roof & near face (0-1-5-4)
    cv2.fillPoly(canvas, [pts[[4, 5, 6, 7]]], top_c)
    cv2.fillPoly(canvas, [pts[[0, 1, 5, 4]]], front_c)

    # Simple rear windshield + taillights on near face
    tl1 = (int(0.85 * pts[0][0] + 0.15 * pts[1][0]), int(0.45 * pts[0][1] + 0.55 * pts[4][1]))
    tl2 = (int(0.15 * pts[0][0] + 0.85 * pts[1][0]), int(0.45 * pts[0][1] + 0.55 * pts[4][1]))
    cv2.circle(canvas, tl1, 3, (30, 30, 235), -1)
    cv2.circle(canvas, tl2, 3, (30, 30, 235), -1)

    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, j in edges:
        cv2.line(canvas, tuple(pts[i]), tuple(pts[j]), (25, 25, 25), 1, cv2.LINE_AA)


def _draw_3d_pedestrian(
    canvas: np.ndarray,
    ipm: PinholeIPM,
    ped: SimPedestrian,
    world: SimWorld,
) -> None:
    kps3 = ped.skeleton_3d_ego(world.ego_y, world.t, world.road_slope)
    uv, valid = ipm.project_points_3d_to_pixel(kps3)
    if not np.any(valid):
        return
    cam_origin = np.array([0.0, ipm.calib.y_cam_offset, ipm.calib.height_m], dtype=np.float64)

    visible_joint = np.zeros(17, dtype=bool)
    for idx in range(17):
        if not valid[idx]:
            continue
        occluded = any(
            obs.ray_hits_box(cam_origin, kps3[idx], world.ego_y, world.t, world.road_slope)
            for obs in world.obstacles
        )
        visible_joint[idx] = not occluded

    for j1, j2 in LIMBS:
        if not (visible_joint[j1] and visible_joint[j2]):
            continue
        p1 = (int(round(uv[j1, 0])), int(round(uv[j1, 1])))
        p2 = (int(round(uv[j2, 0])), int(round(uv[j2, 1])))
        if j1 in (5, 7, 9, 11, 13, 15) and j2 in (5, 7, 9, 11, 13, 15):
            c = COLOR_LEFT
        elif j1 in (6, 8, 10, 12, 14, 16) and j2 in (6, 8, 10, 12, 14, 16):
            c = COLOR_RIGHT
        else:
            c = COLOR_CENTER
        cv2.line(canvas, p1, p2, c, 2, cv2.LINE_AA)

    if visible_joint[0]:
        head_pt = (int(round(uv[0, 0])), int(round(uv[0, 1])))
        cv2.circle(canvas, head_pt, 4, (240, 230, 210), -1, cv2.LINE_AA)


def render_dual_pane_hud(
    ctx: FrameContext,
    metrics_snapshot: Optional[Dict[str, float]] = None,
    bev_width: int = 420,
    show_world_state: bool = True,
) -> np.ndarray:
    """Render left 3D HUD camera view and right live BEV diagnostic radar."""
    left = ctx.frame_bgr.copy()
    h, w = left.shape[:2]
    ipm = PinholeIPM(ctx.camera_calib) if ctx.camera_calib is not None else None

    risk_by_key: Dict[Tuple[str, int], ObjectRisk] = {}
    if ctx.risk is not None:
        for r in ctx.risk.object_risks:
            risk_by_key[(r.obj_class, r.obj_id)] = r

    # 1. Draw T3 / degraded blind-spot ground sectors on left pane
    shadow_map: Dict[int, ShadowPolygon] = {s.obstacle_id: s for s in ctx.blind_sectors}
    obs_map: Dict[int, ObstacleTrack] = {o.obstacle_id: o for o in ctx.obstacles}
    for sh in ctx.blind_sectors:
        obs = obs_map.get(sh.obstacle_id)
        if ctx.camera_calib is None and sh.sector_2d_px is not None:
            overlay = left.copy()
            cv2.fillPoly(overlay, [np.round(sh.sector_2d_px).astype(np.int32)], COLOR_GRAY)
            cv2.addWeighted(overlay, 0.25, left, 0.75, 0, left)
        elif ipm is not None and sh.shadow_bev is not None and obs is not None and (obs.hypo_level != "none" or obs.has_person):
            pts_bev = sh.shadow_bev.copy()
            pts_bev[:, 1] = np.maximum(pts_bev[:, 1], 1.5)
            pts3 = np.column_stack([pts_bev[:, 0], pts_bev[:, 1], np.zeros(len(pts_bev))])
            uv, ok = ipm.project_points_3d_to_pixel(pts3)
            if np.all(ok):
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [np.round(uv).astype(np.int32)], 255)
                # Keep ground shadow behind/beside obstacle instead of tinting the 3D vehicle body
                for o_clip in ctx.obstacles:
                    ox1, oy1, ox2, oy2 = [int(round(v)) for v in o_clip.bbox_px]
                    cv2.rectangle(mask, (ox1, oy1), (ox2, oy2), 0, -1)
                alpha = 0.28 if obs.hypo_level == "high" else 0.16
                sel = mask > 0
                if np.any(sel):
                    yellow_arr = np.array(COLOR_YELLOW, dtype=np.float32)
                    left[sel] = np.clip((1.0 - alpha) * left[sel].astype(np.float32) + alpha * yellow_arr, 0, 255).astype(np.uint8)

            t3_risk = risk_by_key.get(("O.hypo", obs.obstacle_id))
            if t3_risk is not None and sh.corner_C_bev is not None:
                c_px = ipm.project_3d_to_pixel(np.array([sh.corner_C_bev[0], sh.corner_C_bev[1], 0.0]))
                if c_px is not None:
                    cv2.circle(left, (int(c_px[0]), int(c_px[1])), 5, COLOR_YELLOW, -1, cv2.LINE_AA)
                    _draw_badge(left, t3_risk.badge_text, int(c_px[0]) - 20, int(c_px[1]) - 10, COLOR_YELLOW)

    # 2. Draw obstacle T1 boxes
    for obs in ctx.obstacles:
        r = risk_by_key.get(("O", obs.obstacle_id))
        st = r.state if r is not None else "CRUISE"
        if st == "ALERT":
            c = COLOR_RED
            thick = 4 if int(ctx.frame_ts * 10) % 2 == 0 else 2
        elif st == "CAUTION_TRACK":
            c = COLOR_YELLOW
            thick = 2
        elif st == "DEGRADED":
            c = COLOR_GRAY
            thick = 2
        else:
            c = COLOR_WHITE
            thick = 1
        x1, y1, x2, y2 = [int(round(v)) for v in obs.bbox_px]
        cv2.rectangle(left, (x1, y1), (x2, y2), c, thick, cv2.LINE_AA)
        if r is not None and st in ("ALERT", "CAUTION_TRACK", "DEGRADED"):
            _draw_badge(left, r.badge_text, x1, y1 - 4, c, (255, 255, 255) if c == COLOR_RED else (15, 15, 15))

    # 3. Draw T2 latent pedestrian 2Hz dashed box & exit point E
    blink_2hz_on = (int(ctx.frame_ts * 4) % 2) == 0
    for lat in ctx.latent:
        if lat.status != "ACTIVE" or ipm is None:
            continue
        lx, ly = lat.L_current_bev
        if ly <= 0.5:
            continue
        p_bot = ipm.project_3d_to_pixel(np.array([lx, ly, 0.0]))
        p_top = ipm.project_3d_to_pixel(np.array([lx, ly, 1.70]))
        if p_bot is not None and p_top is not None:
            bh = max(24, int(round(p_bot[1] - p_top[1])))
            bw = max(14, int(round(bh * 0.35)))
            cx_i = int(round(p_bot[0]))
            rx1, ry1 = cx_i - bw // 2, int(round(p_top[1]))
            rx2, ry2 = cx_i + bw // 2, int(round(p_bot[1]))
            if blink_2hz_on or lat.t2_level == "low":
                draw_dashed_rect(left, (rx1, ry1), (rx2, ry2), COLOR_YELLOW, thickness=2)
            r_lat = risk_by_key.get(("L", lat.latent_id))
            if r_lat is not None:
                _draw_badge(left, r_lat.badge_text, rx1, ry1 - 4, COLOR_YELLOW)

        if lat.exit_point_E is not None:
            e_px = ipm.project_3d_to_pixel(np.array([lat.exit_point_E[0], lat.exit_point_E[1], 0.0]))
            if e_px is not None:
                ex_i, ey_i = int(round(e_px[0])), int(round(e_px[1]))
                cv2.drawMarker(left, (ex_i, ey_i), COLOR_YELLOW, cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)

    # 4. Draw visible pedestrians P
    for tr in ctx.tracks:
        if tr.time_since_update > 0 or tr.status == "OCCLUDED":
            continue
        r = risk_by_key.get(("P", tr.track_id))
        st = r.state if r is not None else "TRACK_WATCH"
        if st == "ALERT":
            c = COLOR_RED
            thick = 4 if int(ctx.frame_ts * 10) % 2 == 0 else 2
        elif st == "CAUTION_TRACK":
            c = COLOR_YELLOW
            thick = 2
        elif st == "DEGRADED":
            c = COLOR_GRAY
            thick = 2
        else:
            c = COLOR_WHITE
            thick = 2
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox_px]
        cv2.rectangle(left, (x1, y1), (x2, y2), c, thick, cv2.LINE_AA)

        if tr.traj_px is not None and len(tr.traj_px) > 1:
            pts_t = np.round(tr.traj_px).astype(np.int32)
            for i in range(len(pts_t) - 1):
                cv2.line(left, tuple(pts_t[i]), tuple(pts_t[i + 1]), c, 2, cv2.LINE_AA)

        if r is not None:
            txt_c = (255, 255, 255) if c == COLOR_RED else (15, 15, 15)
            _draw_badge(left, r.badge_text, x1, y1 - 4, c, txt_c)

    # 5. Top HUD bar & DEGRADED banner
    g_state = ctx.risk.global_state if ctx.risk is not None else "CRUISE"
    g_tier = ctx.risk.global_tier if ctx.risk is not None else "T1"
    voice = ctx.risk.voice_cmd if ctx.risk is not None else ""
    degraded = ctx.risk.degraded_reason if ctx.risk is not None else None

    bar_color = (35, 35, 40)
    if g_state == "ALERT":
        bar_color = (25, 25, 150)
    elif g_state in ("CAUTION_BLIND", "CAUTION_TRACK"):
        bar_color = (25, 95, 130)

    cv2.rectangle(left, (0, 0), (w, 34), bar_color, -1)
    scen = ctx.ground_truth.scenario_name if ctx.ground_truth is not None else "LIVE"
    spd_str = f"{ctx.v_ego * 3.6:.0f}km/h" if ctx.v_ego is not None else "NO_SPEED"
    pitch_str = f"{math.degrees(ctx.camera_calib.pitch_rad):.1f}deg" if ctx.camera_calib is not None else "NO_CALIB"
    header = f"[{g_state} / {g_tier}]  {scen}  |  v:{spd_str}  pitch:{pitch_str}"
    cv2.putText(left, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
    if voice:
        cv2.putText(left, voice, (w - 310, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLOR_YELLOW, 2, cv2.LINE_AA)

    if degraded is not None:
        _draw_badge(left, f"DEGRADED: {degraded}", 10, 62, COLOR_GRAY, (15, 15, 15), 0.48)

    # Bottom hotkey bar
    cv2.rectangle(left, (0, h - 22), (w, h), (22, 24, 28), -1)
    cv2.putText(
        left,
        "[1-7] Scenario  [Space] Pause  [.] Step  [W/S] Speed  [Q/E] Pitch  [V] NoSpeed  [K] NoCalib  [L] WorldState  [R] Reset",
        (10, h - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (190, 195, 200),
        1,
        cv2.LINE_AA,
    )

    # 6. Right BEV panel
    right = _render_bev_panel(ctx, bev_width, h, metrics_snapshot)
    top_canvas = np.hstack([left, right])
    if not show_world_state:
        return top_canvas
    ws_panel = _render_world_state_panel(ctx, top_canvas.shape[1], 200)
    return np.vstack([top_canvas, ws_panel])


def _render_bev_panel(
    ctx: FrameContext,
    pw: int,
    ph: int,
    metrics_snapshot: Optional[Dict[str, float]],
) -> np.ndarray:
    bev = np.full((ph, pw, 3), (24, 28, 34), dtype=np.uint8)
    x_span = 8.0   # [-8, +8]m
    y_min, y_max = -2.0, 38.0
    map_h = ph - 110

    def to_px(x_m: float, y_m: float) -> Tuple[int, int]:
        px = int(round((x_m + x_span) / (2.0 * x_span) * (pw - 20) + 10))
        py = int(round(map_h - ((y_m - y_min) / (y_max - y_min)) * (map_h - 20) - 10))
        return (px, py)

    # Metric grid
    for xm in range(-6, 7, 2):
        p1, p2 = to_px(float(xm), y_min), to_px(float(xm), y_max)
        cv2.line(bev, p1, p2, (42, 48, 56), 1)
    for ym in range(0, 36, 5):
        p1, p2 = to_px(-x_span, float(ym)), to_px(x_span, float(ym))
        cv2.line(bev, p1, p2, (42, 48, 56), 1)
        cv2.putText(bev, f"{ym}m", (4, p1[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 130, 140), 1)

    # Shaded ego driving corridor |X| <= 1.2m
    c1, c2 = to_px(-1.2, y_max), to_px(1.2, 0.0)
    overlay = bev.copy()
    cv2.rectangle(overlay, c1, c2, (45, 70, 50), -1)
    cv2.addWeighted(overlay, 0.45, bev, 0.55, 0, bev)

    # Ego vehicle box
    e1, e2 = to_px(-0.9, 0.0), to_px(0.9, -2.0)
    cv2.rectangle(bev, e1, e2, (200, 200, 210), -1)

    # Ground-truth overlay (thin green)
    if ctx.ground_truth is not None:
        for gt_obs in ctx.ground_truth.obstacles:
            fp = gt_obs.get("footprint_bev")
            if fp is not None:
                pts = np.array([to_px(p[0], p[1]) for p in fp], dtype=np.int32)
                cv2.polylines(bev, [pts], True, COLOR_GREEN, 1, cv2.LINE_AA)
        for gt_ped in ctx.ground_truth.pedestrians:
            px, py = gt_ped["pos_bev"]
            cv2.circle(bev, to_px(px, py), 4, COLOR_GREEN, 1, cv2.LINE_AA)

    # Blind-spot shadow sectors
    for sh in ctx.blind_sectors:
        if sh.shadow_bev is not None:
            pts = np.array([to_px(p[0], p[1]) for p in sh.shadow_bev], dtype=np.int32)
            ov = bev.copy()
            cv2.fillPoly(ov, [pts], (0, 180, 220))
            cv2.addWeighted(ov, 0.25, bev, 0.75, 0, bev)
        if sh.corner_C_bev is not None:
            cv2.drawMarker(bev, to_px(*sh.corner_C_bev), COLOR_YELLOW, cv2.MARKER_DIAMOND, 9, 2)

    # Estimated obstacle footprints
    for obs in ctx.obstacles:
        if obs.footprint_bev is not None:
            pts = np.array([to_px(p[0], p[1]) for p in obs.footprint_bev], dtype=np.int32)
            c = COLOR_RED if obs.in_corridor and obs.collision_ttc is not None and obs.collision_ttc <= 1.5 else (235, 165, 50)
            cv2.polylines(bev, [pts], True, c, 2, cv2.LINE_AA)

    # Active pedestrians & kinematic rays
    for tr in ctx.tracks:
        if tr.time_since_update > 0 or tr.status == "OCCLUDED" or tr.pos_bev is None:
            continue
        pt = to_px(*tr.pos_bev)
        cv2.circle(bev, pt, 5, COLOR_WHITE, -1)
        if tr.traj_bev is not None and len(tr.traj_bev) > 0:
            tpts = np.array([to_px(p[0], p[1]) for p in tr.traj_bev], dtype=np.int32)
            cv2.polylines(bev, [tpts], False, COLOR_YELLOW, 2, cv2.LINE_AA)

    # Latent pedestrians L + exit E
    for lat in ctx.latent:
        if lat.status != "ACTIVE":
            continue
        p_l = to_px(*lat.L_current_bev)
        cv2.circle(bev, p_l, 6, COLOR_YELLOW, 2)
        if lat.exit_point_E is not None:
            p_e = to_px(*lat.exit_point_E)
            cv2.line(bev, p_l, p_e, COLOR_YELLOW, 1, cv2.LINE_AA)
            cv2.drawMarker(bev, p_e, COLOR_RED, cv2.MARKER_CROSS, 10, 2)

    # Title & live metrics footer
    cv2.putText(bev, "BEV RADAR (GT=Green, Est=Color)", (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 220, 225), 1, cv2.LINE_AA)
    y_info = map_h + 18
    cv2.line(bev, (0, map_h), (pw, map_h), (65, 70, 80), 1)
    snap = metrics_snapshot or {}
    lines = [
        f"Frame: {ctx.frame_idx}  |  State: {ctx.risk.global_state if ctx.risk else 'CRUISE'}",
        f"IPM Err: {snap.get('last_ipm_err_m', 0.0):.2f}m  |  FP IoU: {snap.get('last_fp_iou', 0.0):.2f}",
        f"Active P: {sum(1 for t in ctx.tracks if t.time_since_update == 0 and t.status != 'OCCLUDED')}  |  L: {sum(1 for l in ctx.latent if l.status == 'ACTIVE')}  |  O: {len(ctx.obstacles)}",
    ]
    if ctx.latent:
        lat0 = ctx.latent[0]
        if lat0.t_exit is not None:
            lines.append(f"T2 Latent: status={lat0.status}  t_exit={lat0.t_exit:.2f}s  lvl={lat0.t2_level}")
        else:
            lines.append(f"T2 Latent: status={lat0.status}")
    for i, line in enumerate(lines[:4]):
        cv2.putText(bev, line, (12, y_info + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 218, 225), 1, cv2.LINE_AA)

    return bev


def _render_world_state_panel(ctx: FrameContext, total_w: int, panel_h: int = 200) -> np.ndarray:
    """Render live FRAME LIST (raw frame detections) -> WORLD STATE (persistent registry) panel."""
    panel = np.full((panel_h, total_w, 3), (18, 21, 26), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Header bar across panel
    cv2.rectangle(panel, (0, 0), (total_w, 26), (30, 35, 44), -1)
    cv2.line(panel, (0, 0), (total_w, 0), (70, 78, 90), 1)
    cv2.putText(panel, "FRAME LIST (Raw Detections - No ID)", (12, 18), font, 0.44, (130, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"WORLD STATE (Persistent Cross-Frame List)  |  FrameContext #{ctx.frame_idx}",
        (488, 18),
        font,
        0.44,
        (130, 240, 175),
        1,
        cv2.LINE_AA,
    )

    # Vertical bridge between FRAME LIST (0..430) and WORLD STATE (475..1380)
    cv2.line(panel, (430, 26), (430, panel_h), (55, 62, 72), 1)
    cv2.line(panel, (475, 26), (475, panel_h), (55, 62, 72), 1)
    cv2.putText(panel, "TRACK", (433, 86), font, 0.36, (170, 185, 200), 1, cv2.LINE_AA)
    cv2.arrowedLine(panel, (437, 102), (468, 102), (0, 215, 255), 2, tipLength=0.35)

    # Left: Raw frame detections (det_pose & det_obj)
    y_left = 46
    if ctx.det_pose:
        for i, dp in enumerate(ctx.det_pose[:3]):
            x1, y1, x2, y2 = [int(round(v)) for v in dp.bbox_px]
            line = f"det_pose[{i}]: person ({x1},{y1})-({x2},{y2}) c={dp.score:.2f}"
            cv2.putText(panel, line, (12, y_left), font, 0.39, (220, 232, 245), 1, cv2.LINE_AA)
            y_left += 22
    else:
        cv2.putText(panel, "det_pose: [EMPTY - occluded / none]", (12, y_left), font, 0.39, (120, 180, 210), 1, cv2.LINE_AA)
        y_left += 22

    if ctx.det_obj:
        for i, do in enumerate(ctx.det_obj[:3]):
            x1, y1, x2, y2 = [int(round(v)) for v in do.bbox_px]
            stale_tag = " [stale]" if do.stale else ""
            line = f"det_obj[{i}]: {do.cls_name} ({x1},{y1})-({x2},{y2}) c={do.score:.2f}{stale_tag}"
            cv2.putText(panel, line, (12, y_left), font, 0.39, (240, 205, 145), 1, cv2.LINE_AA)
            y_left += 22
    else:
        cv2.putText(panel, "det_obj: [EMPTY]", (12, y_left), font, 0.39, (145, 150, 160), 1, cv2.LINE_AA)

    # Right: Persistent WorldState table
    cols = [
        ("TYPE", 488),
        ("ID", 535),
        ("STATUS", 578),
        ("POS_BEV (X,Y)", 678),
        ("VEL (vx,vy)", 820),
        ("LINK / INFO", 958),
        ("RISK", 1152),
    ]
    for title, cx_col in cols:
        cv2.putText(panel, title, (cx_col, 44), font, 0.38, (150, 165, 180), 1, cv2.LINE_AA)
    cv2.line(panel, (486, 51), (total_w - 10, 51), (55, 62, 72), 1)

    ws = ctx.world_state
    calibrated = ctx.camera_calib is not None
    rows = ws.build_rows(ctx.risk, calibrated=calibrated) if ws is not None else []
    hl_colors = {
        "red": (85, 85, 255),
        "amber": (0, 215, 255),
        "amber_dashed": (90, 235, 255),
        "white": (235, 240, 245),
        "dim": (135, 145, 155),
    }

    y_row = 69
    for row in rows[:5]:
        col = hl_colors.get(row.highlight, (235, 240, 245))
        status_txt = f"[{row.status}]" if row.highlight == "amber_dashed" else row.status
        vals = [
            (row.entity_type, 488),
            (str(row.entity_id), 535),
            (status_txt, 578),
            (row.pos_bev_str, 678),
            (row.vel_str, 820),
            (row.relation_str, 958),
            (row.risk_str, 1152),
        ]
        for txt, cx_col in vals:
            cv2.putText(panel, txt, (cx_col, y_row), font, 0.39, col, 1, cv2.LINE_AA)
        y_row += 22

    if len(rows) > 5:
        cv2.putText(panel, f"... +{len(rows) - 5} more entities", (488, y_row), font, 0.37, (145, 155, 165), 1, cv2.LINE_AA)

    # Summary footer
    cv2.line(panel, (486, panel_h - 24), (total_w - 10, panel_h - 24), (45, 50, 60), 1)
    if ws is not None:
        p_act = sum(1 for t in ws.pedestrians.values() if t.status == "ACTIVE")
        p_occ = sum(1 for t in ws.pedestrians.values() if t.status != "ACTIVE")
        l_act = sum(1 for l in ws.latents.values() if l.status == "ACTIVE")
        l_dor = sum(1 for l in ws.latents.values() if l.status != "ACTIVE")
        o_sta = sum(1 for o in ws.obstacles.values() if o.is_static)
        o_has = sum(1 for o in ws.obstacles.values() if o.has_person)
        foot = (
            f"Summary: P={len(ws.pedestrians)} (active:{p_act}, occ:{p_occ})  |  "
            f"L={len(ws.latents)} (active:{l_act}, dormant:{l_dor})  |  "
            f"O={len(ws.obstacles)} (static:{o_sta}, has_P:{o_has})"
        )
    else:
        foot = "Summary: WorldState empty"
    cv2.putText(panel, foot, (488, panel_h - 7), font, 0.39, (180, 195, 210), 1, cv2.LINE_AA)

    return panel
