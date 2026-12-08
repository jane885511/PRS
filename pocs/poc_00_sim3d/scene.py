"""3D world primitives: obstacles, articulated COCO-17 pedestrians, and ray-box occlusion."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class SimObstacle:
    """3D axis-aligned roadside/corridor obstacle in world BEV coordinates."""

    gt_id: int
    cls_name: str
    x_center: float
    y_near: float
    width: float
    length: float
    height: float
    vx: float = 0.0
    vy: float = 0.0
    color_bgr: Tuple[int, int, int] = (140, 105, 65)

    def bounds_ego(self, ego_y: float, t: float) -> Tuple[float, float, float, float]:
        xc = self.x_center + self.vx * t
        yn = self.y_near + self.vy * t - ego_y
        return (
            xc - 0.5 * self.width,
            xc + 0.5 * self.width,
            yn,
            yn + self.length,
        )

    def center_ego(self, ego_y: float, t: float) -> Tuple[float, float]:
        x1, x2, y1, y2 = self.bounds_ego(ego_y, t)
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))

    def footprint_gt_bev(self, ego_y: float, t: float) -> np.ndarray:
        x1, x2, y1, y2 = self.bounds_ego(ego_y, t)
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)

    def corners_3d_ego(self, ego_y: float, t: float, road_slope: float = 0.0) -> np.ndarray:
        """Return (8, 3) corners in ego frame: 0..3 bottom CCW, 4..7 top CCW."""
        x1, x2, y1, y2 = self.bounds_ego(ego_y, t)
        z_b1 = y1 * road_slope
        z_b2 = y2 * road_slope
        return np.array(
            [
                [x1, y1, z_b1],
                [x2, y1, z_b1],
                [x2, y2, z_b2],
                [x1, y2, z_b2],
                [x1, y1, z_b1 + self.height],
                [x2, y1, z_b1 + self.height],
                [x2, y2, z_b2 + self.height],
                [x1, y2, z_b2 + self.height],
            ],
            dtype=np.float64,
        )

    def ray_hits_box(
        self,
        origin_veh: np.ndarray,
        target_veh: np.ndarray,
        ego_y: float,
        t: float,
        road_slope: float = 0.0,
    ) -> bool:
        """Return True if segment origin_veh -> target_veh is occluded by this 3D obstacle."""
        x1, x2, y1, y2 = self.bounds_ego(ego_y, t)
        if y2 <= 0.2:
            return False

        ray = target_veh - origin_veh
        # Transform Z relative to sloped road surface: z_rel = z - y * road_slope in [0, height]
        o_z_rel = origin_veh[2] - origin_veh[1] * road_slope
        r_z_rel = ray[2] - ray[1] * road_slope

        mins = (x1, y1, 0.0)
        maxs = (x2, y2, self.height)
        orig = (float(origin_veh[0]), float(origin_veh[1]), float(o_z_rel))
        dirs = (float(ray[0]), float(ray[1]), float(r_z_rel))

        t_min = 0.0
        t_max = 0.995  # strictly before reaching target point
        for axis in range(3):
            d = dirs[axis]
            o = orig[axis]
            lo = mins[axis]
            hi = maxs[axis]
            if abs(d) < 1e-9:
                if o < lo or o > hi:
                    return False
            else:
                inv = 1.0 / d
                t1 = (lo - o) * inv
                t2 = (hi - o) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return False
        return t_max > max(0.01, t_min)


@dataclass
class SimPedestrian:
    """Articulated 3D COCO-17 pedestrian in world BEV coordinates."""

    gt_id: int
    x_start: float
    y_start: float
    vx: float
    vy: float
    height: float = 1.70
    start_move_t: float = 0.0
    p_cross_base: float = 0.85

    def active_velocity(self, t: float) -> Tuple[float, float]:
        if t < self.start_move_t:
            return (0.0, 0.0)
        return (self.vx, self.vy)

    def pos_ego(self, ego_y: float, t: float) -> Tuple[float, float]:
        dt_move = max(0.0, t - self.start_move_t)
        xw = self.x_start + self.vx * dt_move
        yw = self.y_start + self.vy * dt_move
        return (xw, yw - ego_y)

    def p_cross_at(self, t: float) -> float:
        return float(self.p_cross_base)

    def skeleton_3d_ego(
        self,
        ego_y: float,
        t: float,
        road_slope: float = 0.0,
    ) -> np.ndarray:
        """Generate (17, 3) COCO-17 3D joint positions in ego vehicle coordinates."""
        px, py = self.pos_ego(ego_y, t)
        z0 = py * road_slope
        h = self.height

        vx, vy = self.active_velocity(t)
        speed = math.hypot(vx, vy)
        if speed > 0.05:
            fwd_x, fwd_y = vx / speed, vy / speed
        else:
            # Facing road center when standing at roadside
            fwd_x, fwd_y = (-1.0 if px >= 0.0 else 1.0), 0.0
        # Right vector perpendicular to forward in X-Y plane
        right_x, right_y = fwd_y, -fwd_x

        stride_amp = 0.28 * min(1.0, speed / 1.3) if speed > 0.05 else 0.0
        phase = 2.0 * math.pi * 1.6 * max(0.0, t - self.start_move_t)
        leg_swing = stride_amp * math.sin(phase)
        arm_swing = 0.20 * min(1.0, speed / 1.3) * math.sin(phase + math.pi)
        bob = 0.02 * abs(math.sin(phase)) if speed > 0.05 else 0.0

        # Local (right, forward, up) offsets for 17 COCO joints
        local = np.array(
            [
                [0.00, 0.05, 0.94 * h + bob],   # 0 nose
                [-0.03, 0.04, 0.96 * h + bob],  # 1 left eye
                [0.03, 0.04, 0.96 * h + bob],   # 2 right eye
                [-0.07, 0.00, 0.95 * h + bob],  # 3 left ear
                [0.07, 0.00, 0.95 * h + bob],   # 4 right ear
                [-0.18, 0.00, 0.81 * h + bob],  # 5 left shoulder
                [0.18, 0.00, 0.81 * h + bob],   # 6 right shoulder
                [-0.22, arm_swing * 0.6, 0.65 * h + bob],   # 7 left elbow
                [0.22, -arm_swing * 0.6, 0.65 * h + bob],   # 8 right elbow
                [-0.23, arm_swing * 1.2, 0.50 * h + bob],   # 9 left wrist
                [0.23, -arm_swing * 1.2, 0.50 * h + bob],   # 10 right wrist
                [-0.11, 0.00, 0.53 * h + bob],  # 11 left hip
                [0.11, 0.00, 0.53 * h + bob],   # 12 right hip
                [-0.11, leg_swing * 0.5, 0.28 * h],         # 13 left knee
                [0.11, -leg_swing * 0.5, 0.28 * h],         # 14 right knee
                [-0.11, leg_swing, 0.02],                   # 15 left ankle
                [0.11, -leg_swing, 0.02],                   # 16 right ankle
            ],
            dtype=np.float64,
        )

        pts = np.zeros((17, 3), dtype=np.float64)
        pts[:, 0] = px + local[:, 0] * right_x + local[:, 1] * fwd_x
        pts[:, 1] = py + local[:, 0] * right_y + local[:, 1] * fwd_y
        pts[:, 2] = z0 + local[:, 2]
        return pts


@dataclass
class SimWorld:
    """Mutable 3D simulator world state."""

    scenario_name: str
    obstacles: List[SimObstacle] = field(default_factory=list)
    pedestrians: List[SimPedestrian] = field(default_factory=list)
    v_ego: Optional[float] = 8.333
    ego_y: float = 0.0
    t: float = 0.0
    dt: float = 1.0 / 30.0
    pitch_delta_rad: float = 0.0
    pitch_osc_amp_rad: float = 0.0
    pitch_osc_hz: float = 0.5
    road_slope: float = 0.0
    curb_clip_ratio: float = 0.0
    pixel_noise_std: float = 0.0
    duration_s: float = 4.0

    def current_pitch_delta(self) -> float:
        osc = 0.0
        if self.pitch_osc_amp_rad != 0.0:
            osc = self.pitch_osc_amp_rad * math.sin(2.0 * math.pi * self.pitch_osc_hz * self.t)
        return self.pitch_delta_rad + osc

    def step(self) -> None:
        self.t += self.dt
        if self.v_ego is not None:
            self.ego_y += float(self.v_ego) * self.dt
