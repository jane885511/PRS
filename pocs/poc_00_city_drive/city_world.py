"""Pure-Python 3D drivable city grid, kinematic ego vehicle, buildings, NPC cars, and pedestrians."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple

import numpy as np

# 3x3 avenue layout: corridors along X and Y in {-45, 0, +45}
AVENUE_CENTERS: Tuple[float, ...] = (-45.0, 0.0, 45.0)
ROAD_HALF_WIDTH: float = 5.0
SIDEWALK_OUTER: float = 7.5
WORLD_HALF_EXTENT: float = 76.0

# Block spans between avenues (width >= 21.5m so buildings sit safely back from sidewalks)
_BLOCK_SPANS: Tuple[Tuple[float, float], ...] = (
    (-74.0, -52.5),
    (-37.5, -7.5),
    (7.5, 37.5),
    (52.5, 74.0),
)


def world_to_ego(
    pts_world: np.ndarray,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> np.ndarray:
    """Transform world coordinates (East, North, Up) to ego frame (Right, Forward, Up).

    ``ego_yaw == 0`` faces North (``+Y_world``), positive yaw rotates clockwise toward East (``+X_world``).
    Accepts shape ``(3,)`` or ``(N, 3)``.
    """
    arr = np.asarray(pts_world, dtype=np.float64)
    single = arr.ndim == 1
    pts = arr.reshape(1, 3) if single else arr
    dx = pts[:, 0] - ego_x
    dy = pts[:, 1] - ego_y
    c = math.cos(ego_yaw)
    s = math.sin(ego_yaw)
    out = np.empty_like(pts)
    out[:, 0] = dx * c - dy * s
    out[:, 1] = dx * s + dy * c
    out[:, 2] = pts[:, 2]
    return out[0] if single else out


def world_xy_to_ego(
    wx: float,
    wy: float,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> Tuple[float, float]:
    """Transform a single 2D world point into ego BEV ``(x_right, y_forward)``."""
    dx = wx - ego_x
    dy = wy - ego_y
    c = math.cos(ego_yaw)
    s = math.sin(ego_yaw)
    return dx * c - dy * s, dx * s + dy * c


def world_vec_to_ego(vx: float, vy: float, ego_yaw: float) -> Tuple[float, float]:
    """Rotate a 2D world vector ``(vx, vy)`` into ego BEV frame."""
    c = math.cos(ego_yaw)
    s = math.sin(ego_yaw)
    return vx * c - vy * s, vx * s + vy * c


def ego_to_world(
    xe: float,
    ye: float,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
) -> Tuple[float, float]:
    """Transform an ego BEV point ``(x_right, y_forward)`` back into world ``(wx, wy)``."""
    c = math.cos(ego_yaw)
    s = math.sin(ego_yaw)
    wx = ego_x + xe * c + ye * s
    wy = ego_y - xe * s + ye * c
    return wx, wy


def _ray_hits_aabb(
    ray_orig: np.ndarray,
    ray_end: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> bool:
    """Slab-method segment intersection test for ``t in (0.005, 0.995)``."""
    d = ray_end - ray_orig
    tmin = 0.005
    tmax = 0.995
    for axis in range(3):
        if abs(d[axis]) < 1e-8:
            if ray_orig[axis] < bmin[axis] or ray_orig[axis] > bmax[axis]:
                return False
        else:
            inv_d = 1.0 / d[axis]
            t1 = (bmin[axis] - ray_orig[axis]) * inv_d
            t2 = (bmax[axis] - ray_orig[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def _box_corners_world(
    cx: float,
    cy: float,
    yaw: float,
    width: float,
    length: float,
    height: float,
) -> np.ndarray:
    """Return 8 corners (bottom CCW [SW, SE, NE, NW], then top CCW) in world coords."""
    hw = 0.5 * width
    hl = 0.5 * length
    # Local frame matches ego convention: x=right, y=forward, z=up
    local = np.array(
        [
            [-hw, -hl, 0.0],
            [hw, -hl, 0.0],
            [hw, hl, 0.0],
            [-hw, hl, 0.0],
            [-hw, -hl, height],
            [hw, -hl, height],
            [hw, hl, height],
            [-hw, hl, height],
        ],
        dtype=np.float64,
    )
    c = math.cos(yaw)
    s = math.sin(yaw)
    wx = cx + local[:, 0] * c + local[:, 1] * s
    wy = cy - local[:, 0] * s + local[:, 1] * c
    return np.column_stack([wx, wy, local[:, 2]])


@dataclass
class CityBuilding:
    """Axis-aligned 3D city block building with slab occlusion and ego projection."""

    bld_id: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height: float
    color_bgr: Tuple[int, int, int] = (78, 84, 96)
    accent_bgr: Tuple[int, int, int] = (128, 165, 195)

    def center_world(self) -> Tuple[float, float]:
        return 0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max)

    def corners_3d_world(self) -> np.ndarray:
        return np.array(
            [
                [self.x_min, self.y_min, 0.0],
                [self.x_max, self.y_min, 0.0],
                [self.x_max, self.y_max, 0.0],
                [self.x_min, self.y_max, 0.0],
                [self.x_min, self.y_min, self.height],
                [self.x_max, self.y_min, self.height],
                [self.x_max, self.y_max, self.height],
                [self.x_min, self.y_max, self.height],
            ],
            dtype=np.float64,
        )

    def corners_3d_ego(self, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
        return world_to_ego(self.corners_3d_world(), ego_x, ego_y, ego_yaw)

    def ray_hits_box_world(self, cam_world: np.ndarray, pt_world: np.ndarray) -> bool:
        bmin = np.array([self.x_min, self.y_min, 0.0], dtype=np.float64)
        bmax = np.array([self.x_max, self.y_max, self.height], dtype=np.float64)
        return _ray_hits_aabb(cam_world, pt_world, bmin, bmax)

    def contains_point(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x_min - margin <= x <= self.x_max + margin
            and self.y_min - margin <= y <= self.y_max + margin
        )


@dataclass
class EgoVehicle:
    """User-drivable kinematic bicycle ego vehicle with building collision clamping."""

    x: float = 1.6
    y: float = -24.0
    yaw: float = 0.0
    speed: float = 0.0
    steer_angle: float = 0.0
    wheelbase: float = 2.7
    radius: float = 0.92
    max_speed: float = 16.0
    min_speed: float = -5.0
    max_steer: float = 0.50

    def step(
        self,
        throttle: float,
        brake: float,
        steer_dir: float,
        dt: float,
        buildings: Optional[List[CityBuilding]] = None,
        obstacles: Optional[List["CityObstacle"]] = None,
    ) -> None:
        """Advance vehicle kinematics by ``dt`` seconds under control inputs."""
        throttle = float(max(-1.0, min(1.0, throttle)))
        brake = float(max(0.0, min(1.0, brake)))
        steer_dir = float(max(-1.0, min(1.0, steer_dir)))

        # Steering actuator + gentle self-centering
        if abs(steer_dir) > 1e-3:
            target_steer = steer_dir * self.max_steer
            delta_s = target_steer - self.steer_angle
            step_s = 2.0 * dt
            if abs(delta_s) <= step_s:
                self.steer_angle = target_steer
            else:
                self.steer_angle += math.copysign(step_s, delta_s)
        else:
            decay = 2.4 * dt
            if abs(self.steer_angle) <= decay:
                self.steer_angle = 0.0
            else:
                self.steer_angle -= math.copysign(decay, self.steer_angle)

        # Longitudinal acceleration / braking / rolling drag
        if brake > 1e-3:
            decel = 12.0 * brake * dt
            if abs(self.speed) <= decel:
                self.speed = 0.0
            else:
                self.speed -= math.copysign(decel, self.speed)
        elif throttle > 1e-3:
            self.speed += 5.2 * throttle * dt
        elif throttle < -1e-3:
            if self.speed > 0.25:
                self.speed = max(0.0, self.speed - 8.5 * (-throttle) * dt)
            else:
                self.speed += 3.4 * throttle * dt
        else:
            drag = 1.3 * dt
            if abs(self.speed) <= drag:
                self.speed = 0.0
            else:
                self.speed -= math.copysign(drag, self.speed)

        self.speed = float(max(self.min_speed, min(self.max_speed, self.speed)))

        # Kinematic bicycle update
        if abs(self.speed) > 1e-5:
            yaw_rate = (self.speed / self.wheelbase) * math.tan(self.steer_angle)
            self.yaw = (self.yaw + yaw_rate * dt + math.pi) % (2.0 * math.pi) - math.pi
            self.x += self.speed * math.sin(self.yaw) * dt
            self.y += self.speed * math.cos(self.yaw) * dt

        # Clamp within drivable world border
        limit = WORLD_HALF_EXTENT - self.radius
        if self.x < -limit:
            self.x = -limit
            self.speed = 0.0
        elif self.x > limit:
            self.x = limit
            self.speed = 0.0
        if self.y < -limit:
            self.y = -limit
            self.speed = 0.0
        elif self.y > limit:
            self.y = limit
            self.speed = 0.0

        # Resolve building AABB collisions (minimum penetration axis push-out)
        if buildings:
            r = self.radius
            for bld in buildings:
                ex_min = bld.x_min - r
                ex_max = bld.x_max + r
                ey_min = bld.y_min - r
                ey_max = bld.y_max + r
                if ex_min < self.x < ex_max and ey_min < self.y < ey_max:
                    d_left = self.x - ex_min
                    d_right = ex_max - self.x
                    d_bot = self.y - ey_min
                    d_top = ey_max - self.y
                    m = min(d_left, d_right, d_bot, d_top)
                    if m == d_left:
                        self.x = ex_min
                    elif m == d_right:
                        self.x = ex_max
                    elif m == d_bot:
                        self.y = ey_min
                    else:
                        self.y = ey_max
                    self.speed = 0.0

        # Resolve vehicle-to-vehicle OBB collisions in obstacle local coordinates
        if obstacles:
            r = self.radius
            for obs in obstacles:
                c = math.cos(obs.yaw)
                s = math.sin(obs.yaw)
                dx = self.x - obs.x
                dy = self.y - obs.y
                lx = dx * c - dy * s
                ly = dx * s + dy * c
                hx = 0.5 * obs.width + r
                hy = 0.5 * obs.length + r
                if -hx < lx < hx and -hy < ly < hy:
                    d_left = lx + hx
                    d_right = hx - lx
                    d_bot = ly + hy
                    d_top = hy - ly
                    m = min(d_left, d_right, d_bot, d_top)
                    if m == d_left:
                        lx = -hx
                    elif m == d_right:
                        lx = hx
                    elif m == d_bot:
                        ly = -hy
                    else:
                        ly = hy
                    self.x = obs.x + lx * c + ly * s
                    self.y = obs.y - lx * s + ly * c
                    self.speed = 0.0


@dataclass
class CityObstacle:
    """Parked or cruising NPC 3D vehicle creating blind-spot shadows."""

    gt_id: int
    cls_name: str
    x: float
    y: float
    yaw: float = 0.0
    width: float = 1.85
    length: float = 4.50
    height: float = 1.50
    speed: float = 0.0
    color_bgr: Tuple[int, int, int] = (145, 95, 60)
    patrol_loop: Optional[List[Tuple[float, float]]] = None
    waypoint_idx: int = 0

    def step(self, dt: float) -> None:
        if self.speed <= 0.0 or not self.patrol_loop:
            return
        tx, ty = self.patrol_loop[self.waypoint_idx]
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)
        if dist < 1.2:
            self.waypoint_idx = (self.waypoint_idx + 1) % len(self.patrol_loop)
            tx, ty = self.patrol_loop[self.waypoint_idx]
            dx = tx - self.x
            dy = ty - self.y
            dist = max(1e-6, math.hypot(dx, dy))
        target_yaw = math.atan2(dx, dy)
        # Smooth yaw turn toward waypoint
        diff = (target_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        max_turn = 2.6 * dt
        if abs(diff) <= max_turn:
            self.yaw = target_yaw
        else:
            self.yaw = (self.yaw + math.copysign(max_turn, diff) + math.pi) % (2.0 * math.pi) - math.pi
        step_d = min(dist, self.speed * dt)
        self.x += (dx / dist) * step_d
        self.y += (dy / dist) * step_d

    def corners_3d_world(self) -> np.ndarray:
        return _box_corners_world(self.x, self.y, self.yaw, self.width, self.length, self.height)

    def corners_3d_ego(self, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
        return world_to_ego(self.corners_3d_world(), ego_x, ego_y, ego_yaw)

    def center_ego(self, ego_x: float, ego_y: float, ego_yaw: float) -> Tuple[float, float]:
        return world_xy_to_ego(self.x, self.y, ego_x, ego_y, ego_yaw)

    def footprint_gt_bev(self, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
        corners = self.corners_3d_ego(ego_x, ego_y, ego_yaw)
        return corners[:4, :2].copy()

    def corner_c_ego(self, ego_x: float, ego_y: float, ego_yaw: float) -> Tuple[float, float]:
        fp = self.footprint_gt_bev(ego_x, ego_y, ego_yaw)
        xc, _ = self.center_ego(ego_x, ego_y, ego_yaw)
        # Inner-far corner facing ego roadside: sort by inner-ness toward x=0 and larger y
        order = sorted(
            range(4),
            key=lambda i: (fp[i, 0] if xc >= 0.0 else -fp[i, 0], -fp[i, 1]),
        )
        # Pick the farther of the two inner corners
        inner_two = order[:2]
        best = max(inner_two, key=lambda i: fp[i, 1])
        return float(fp[best, 0]), float(fp[best, 1])

    def ray_hits_box_world(self, cam_world: np.ndarray, pt_world: np.ndarray) -> bool:
        """Transform segment endpoints into obstacle's local frame and test AABB slab."""
        c = math.cos(self.yaw)
        s = math.sin(self.yaw)

        def to_local(p: np.ndarray) -> np.ndarray:
            dx = p[0] - self.x
            dy = p[1] - self.y
            return np.array([dx * c - dy * s, dx * s + dy * c, p[2]], dtype=np.float64)

        bmin = np.array([-0.5 * self.width, -0.5 * self.length, 0.0], dtype=np.float64)
        bmax = np.array([0.5 * self.width, 0.5 * self.length, self.height], dtype=np.float64)
        return _ray_hits_aabb(to_local(cam_world), to_local(pt_world), bmin, bmax)


@dataclass
class CityPedestrian:
    """Autonomous sidewalk/crosswalk/ghost-peek pedestrian with COCO-17 3D skeleton."""

    gt_id: int
    waypoints: List[Tuple[float, float]]
    speed: float = 1.25
    mode: str = "patrol"  # patrol | crosswalk | ghost_peek
    height: float = 1.72
    jacket_bgr: Tuple[int, int, int] = (40, 175, 255)
    pants_bgr: Tuple[int, int, int] = (75, 75, 95)
    phase: float = 0.0
    waypoint_idx: int = 1
    wait_timer: float = 0.0
    triggered: bool = False
    x: float = field(init=False)
    y: float = field(init=False)
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0

    def __post_init__(self) -> None:
        self.x, self.y = float(self.waypoints[0][0]), float(self.waypoints[0][1])
        if len(self.waypoints) < 2:
            self.waypoints.append((self.x, self.y))
        self.waypoint_idx = 1 if len(self.waypoints) > 1 else 0
        dx = self.waypoints[self.waypoint_idx][0] - self.x
        dy = self.waypoints[self.waypoint_idx][1] - self.y
        if math.hypot(dx, dy) > 1e-6:
            self.yaw = math.atan2(dx, dy)

    def step(self, dt: float, ego_x: float, ego_y: float) -> None:
        if self.mode == "ghost_peek" and not self.triggered:
            # Wait hidden behind curb/obstacle until ego approaches within 30m
            if math.hypot(self.x - ego_x, self.y - ego_y) < 30.0:
                self.triggered = True
            else:
                self.vx = 0.0
                self.vy = 0.0
                return

        if self.wait_timer > 0.0:
            self.wait_timer = max(0.0, self.wait_timer - dt)
            self.vx = 0.0
            self.vy = 0.0
            return

        # Yield briefly if ego is very close (< 1.8m)
        if math.hypot(self.x - ego_x, self.y - ego_y) < 1.8:
            self.vx = 0.0
            self.vy = 0.0
            return

        tx, ty = self.waypoints[self.waypoint_idx]
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)
        if dist < 0.25:
            self.waypoint_idx = (self.waypoint_idx + 1) % len(self.waypoints)
            if self.mode == "crosswalk":
                self.wait_timer = 1.0
            elif self.mode == "ghost_peek":
                self.wait_timer = 1.5
            self.vx = 0.0
            self.vy = 0.0
            return

        ux = dx / dist
        uy = dy / dist
        self.vx = ux * self.speed
        self.vy = uy * self.speed
        self.yaw = math.atan2(ux, uy)
        step_d = min(dist, self.speed * dt)
        self.x += ux * step_d
        self.y += uy * step_d
        self.phase += self.speed * dt * 2.3

    def p_cross_at(self) -> float:
        if self.mode == "ghost_peek":
            return 0.92 if self.triggered else 0.72
        if self.mode == "crosswalk":
            if math.hypot(self.vx, self.vy) > 0.3:
                return 0.86
            return 0.48
        # Patrol pedestrians walk along sidewalks: mild intent near curbs
        near_curb = any(
            ROAD_HALF_WIDTH <= abs(self.x - c) <= SIDEWALK_OUTER
            or ROAD_HALF_WIDTH <= abs(self.y - c) <= SIDEWALK_OUTER
            for c in AVENUE_CENTERS
        )
        return 0.28 if near_curb else 0.14

    def skeleton_3d_world(self) -> np.ndarray:
        """Compute COCO-17 3D joint positions in world space around ``(self.x, self.y)``."""
        s_scale = self.height / 1.72
        fx = math.sin(self.yaw)
        fy = math.cos(self.yaw)
        # Pedestrian's own left vector in world XY when facing (fx, fy)
        lx = -fy
        ly = fx

        moving = math.hypot(self.vx, self.vy) > 0.2
        swing = 0.24 * math.sin(self.phase) if moving else 0.0

        # Ground base
        def pt(fwd_off: float, left_off: float, z_m: float) -> List[float]:
            return [
                self.x + fx * fwd_off + lx * left_off,
                self.y + fy * fwd_off + ly * left_off,
                z_m * s_scale,
            ]

        kps = np.array(
            [
                pt(0.06, 0.00, 1.62),  # 0 nose
                pt(0.05, 0.03, 1.65),  # 1 left_eye
                pt(0.05, -0.03, 1.65),  # 2 right_eye
                pt(0.01, 0.07, 1.63),  # 3 left_ear
                pt(0.01, -0.07, 1.63),  # 4 right_ear
                pt(0.00, 0.21, 1.42),  # 5 left_shoulder
                pt(0.00, -0.21, 1.42),  # 6 right_shoulder
                pt(-0.6 * swing, 0.24, 1.16),  # 7 left_elbow
                pt(0.6 * swing, -0.24, 1.16),  # 8 right_elbow
                pt(-1.0 * swing, 0.25, 0.92),  # 9 left_wrist
                pt(1.0 * swing, -0.25, 0.92),  # 10 right_wrist
                pt(0.00, 0.11, 0.92),  # 11 left_hip
                pt(0.00, -0.11, 0.92),  # 12 right_hip
                pt(0.75 * swing, 0.12, 0.50),  # 13 left_knee
                pt(-0.75 * swing, -0.12, 0.50),  # 14 right_knee
                pt(1.30 * swing, 0.12, 0.06),  # 15 left_ankle
                pt(-1.30 * swing, -0.12, 0.06),  # 16 right_ankle
            ],
            dtype=np.float64,
        )
        return kps

    def skeleton_3d_ego(self, ego_x: float, ego_y: float, ego_yaw: float) -> np.ndarray:
        return world_to_ego(self.skeleton_3d_world(), ego_x, ego_y, ego_yaw)


def _default_buildings() -> List[CityBuilding]:
    palettes = [
        ((72, 82, 98), (145, 195, 225)),
        ((86, 78, 72), (210, 175, 130)),
        ((64, 78, 86), (130, 185, 175)),
        ((92, 86, 94), (215, 200, 165)),
    ]
    heights = [
        14.0, 19.0, 12.0, 22.0,
        17.0, 24.0, 15.0, 18.0,
        21.0, 13.0, 26.0, 16.0,
        15.0, 20.0, 18.0, 14.0,
    ]
    buildings: List[CityBuilding] = []
    idx = 0
    for bx0, bx1 in _BLOCK_SPANS:
        for by0, by1 in _BLOCK_SPANS:
            inset = 1.8
            col, acc = palettes[idx % len(palettes)]
            buildings.append(
                CityBuilding(
                    bld_id=idx + 1,
                    x_min=bx0 + inset,
                    x_max=bx1 - inset,
                    y_min=by0 + inset,
                    y_max=by1 - inset,
                    height=heights[idx % len(heights)],
                    color_bgr=col,
                    accent_bgr=acc,
                )
            )
            idx += 1
    return buildings


def _default_obstacles() -> List[CityObstacle]:
    loop_outer_ccw = [
        (43.2, -43.2),
        (43.2, 43.2),
        (-43.2, 43.2),
        (-43.2, -43.2),
    ]
    loop_center_ew = [
        (-43.2, -2.0),
        (43.2, -2.0),
        (43.2, 2.0),
        (-43.2, 2.0),
    ]
    return [
        # Parked blind-spot sedan ahead-right of initial ego spawn (creating right-curb occlusion)
        CityObstacle(
            gt_id=1, cls_name="car", x=3.85, y=-11.5, yaw=0.0,
            width=1.85, length=4.50, height=1.50, color_bgr=(155, 105, 58),
        ),
        # Parked van North of (0,0) intersection on right curb
        CityObstacle(
            gt_id=2, cls_name="van", x=3.85, y=16.0, yaw=0.0,
            width=1.95, length=5.00, height=2.05, color_bgr=(92, 118, 150),
        ),
        # Parked car on left curb South of (0,0)
        CityObstacle(
            gt_id=3, cls_name="car", x=-3.85, y=-16.0, yaw=math.pi,
            width=1.85, length=4.50, height=1.48, color_bgr=(115, 125, 138),
        ),
        # Parked SUV along Eastbound central avenue
        CityObstacle(
            gt_id=4, cls_name="car", x=18.0, y=-3.45, yaw=0.5 * math.pi,
            width=1.90, length=4.70, height=1.65, color_bgr=(70, 130, 95),
        ),
        # Parked truck on North avenue
        CityObstacle(
            gt_id=5, cls_name="truck", x=-16.0, y=41.4, yaw=-0.5 * math.pi,
            width=2.15, length=6.20, height=2.45, color_bgr=(135, 140, 148),
        ),
        # Parked car on West avenue
        CityObstacle(
            gt_id=6, cls_name="car", x=-41.5, y=15.0, yaw=math.pi,
            width=1.85, length=4.50, height=1.50, color_bgr=(175, 130, 80),
        ),
        # Parked car further North on central avenue
        CityObstacle(
            gt_id=7, cls_name="car", x=3.50, y=31.0, yaw=0.0,
            width=1.85, length=4.50, height=1.52, color_bgr=(88, 96, 155),
        ),
        # Cruising NPC #1 on outer avenue loop (starts East-North heading North)
        CityObstacle(
            gt_id=8, cls_name="car", x=43.2, y=-20.0, yaw=0.0,
            width=1.85, length=4.40, height=1.48, speed=5.2,
            color_bgr=(60, 155, 200), patrol_loop=loop_outer_ccw, waypoint_idx=1,
        ),
        # Cruising NPC #2 on outer avenue loop (starts West side heading South)
        CityObstacle(
            gt_id=9, cls_name="car", x=-43.2, y=22.0, yaw=math.pi,
            width=1.85, length=4.50, height=1.50, speed=4.8,
            color_bgr=(180, 90, 95), patrol_loop=loop_outer_ccw, waypoint_idx=3,
        ),
        # Cruising NPC #3 along central East-West avenue
        CityObstacle(
            gt_id=10, cls_name="van", x=22.0, y=2.0, yaw=-0.5 * math.pi,
            width=1.95, length=4.80, height=1.90, speed=4.5,
            color_bgr=(140, 165, 95), patrol_loop=loop_center_ew, waypoint_idx=3,
        ),
    ]


def _default_pedestrians() -> List[CityPedestrian]:
    return [
        # 1. Ghost-peek behind parked car #1 ahead-right of initial ego!
        CityPedestrian(
            gt_id=1, waypoints=[(5.4, -7.2), (-2.0, -7.2)],
            speed=1.45, mode="ghost_peek", jacket_bgr=(40, 185, 255),
        ),
        # 2. Crosswalk at central intersection South leg (y=-6.2)
        CityPedestrian(
            gt_id=2, waypoints=[(-6.2, -6.2), (6.2, -6.2)],
            speed=1.30, mode="crosswalk", jacket_bgr=(55, 210, 140),
        ),
        # 3. Crosswalk at central intersection North leg (y=+6.2)
        CityPedestrian(
            gt_id=3, waypoints=[(6.2, 6.2), (-6.2, 6.2)],
            speed=1.25, mode="crosswalk", jacket_bgr=(80, 175, 245),
        ),
        # 4. Crosswalk at central intersection East leg (x=+6.2)
        CityPedestrian(
            gt_id=4, waypoints=[(6.2, -6.0), (6.2, 6.0)],
            speed=1.20, mode="crosswalk", jacket_bgr=(215, 165, 65),
        ),
        # 5. Sidewalk patrol along central avenue right sidewalk (East side)
        CityPedestrian(
            gt_id=5, waypoints=[(6.0, -35.0), (6.0, -9.0)],
            speed=1.15, mode="patrol", jacket_bgr=(95, 195, 225),
        ),
        # 6. Sidewalk patrol along central avenue left sidewalk (West side)
        CityPedestrian(
            gt_id=6, waypoints=[(-6.0, -8.5), (-6.0, -36.0)],
            speed=1.10, mode="patrol", jacket_bgr=(195, 130, 95),
        ),
        # 7. Ghost-peek near van #2 North of (0,0)
        CityPedestrian(
            gt_id=7, waypoints=[(5.4, 20.0), (-1.5, 20.0)],
            speed=1.50, mode="ghost_peek", jacket_bgr=(60, 145, 255),
        ),
        # 8. Sidewalk patrol North-East block corner
        CityPedestrian(
            gt_id=8, waypoints=[(6.2, 10.0), (6.2, 36.0), (36.0, 36.0), (6.2, 36.0)],
            speed=1.20, mode="patrol", jacket_bgr=(120, 210, 185),
        ),
        # 9. Crosswalk at North-Central (0, 45)
        CityPedestrian(
            gt_id=9, waypoints=[(-6.0, 38.8), (6.0, 38.8)],
            speed=1.35, mode="crosswalk", jacket_bgr=(75, 195, 255),
        ),
        # 10. Crosswalk at East-Central (45, 0)
        CityPedestrian(
            gt_id=10, waypoints=[(38.8, -6.0), (38.8, 6.0)],
            speed=1.30, mode="crosswalk", jacket_bgr=(210, 180, 90),
        ),
        # 11. Crosswalk at West-Central (-45, 0)
        CityPedestrian(
            gt_id=11, waypoints=[(-38.8, 6.0), (-38.8, -6.0)],
            speed=1.25, mode="crosswalk", jacket_bgr=(155, 215, 110),
        ),
        # 12. Sidewalk patrol along South avenue
        CityPedestrian(
            gt_id=12, waypoints=[(-35.0, -39.0), (-9.0, -39.0)],
            speed=1.10, mode="patrol", jacket_bgr=(185, 150, 120),
        ),
        # 13. Sidewalk patrol along East avenue
        CityPedestrian(
            gt_id=13, waypoints=[(39.0, -35.0), (39.0, -9.0)],
            speed=1.18, mode="patrol", jacket_bgr=(90, 180, 230),
        ),
        # 14. Ghost-peek near truck on North avenue
        CityPedestrian(
            gt_id=14, waypoints=[(-20.0, 39.2), (-20.0, 46.5)],
            speed=1.45, mode="ghost_peek", jacket_bgr=(50, 165, 255),
        ),
    ]


class CityWorld:
    """Mutable 3D drivable city simulation state."""

    def __init__(self) -> None:
        self.t: float = 0.0
        self.ego: EgoVehicle = EgoVehicle()
        self.buildings: List[CityBuilding] = _default_buildings()
        self.obstacles: List[CityObstacle] = _default_obstacles()
        self.pedestrians: List[CityPedestrian] = _default_pedestrians()
        self._next_obs_id: int = max(o.gt_id for o in self.obstacles) + 1
        self._next_ped_id: int = max(p.gt_id for p in self.pedestrians) + 1
        self._dynamic_ghost_count: int = 0

    def reset(self) -> None:
        self.__init__()

    def step(
        self,
        throttle: float = 0.0,
        brake: float = 0.0,
        steer_dir: float = 0.0,
        dt: float = 0.05,
    ) -> None:
        """Advance ego, NPC vehicles, and pedestrians by ``dt`` seconds."""
        self.ego.step(throttle, brake, steer_dir, dt, self.buildings, self.obstacles)
        for obs in self.obstacles:
            obs.step(dt)
        for ped in self.pedestrians:
            ped.step(dt, self.ego.x, self.ego.y)
        self.t += dt

    def spawn_ghost_peek_ahead(self) -> CityPedestrian:
        """Spawn a curbside blind-spot vehicle + stepping-out pedestrian ahead of ego."""
        ped_obs_pair_x = None
        limit = WORLD_HALF_EXTENT - 2.0
        for fwd in (16.5, 22.5, 28.0):
            for lat in (2.3, -2.3, 1.9, -1.9):
                ox, oy = ego_to_world(lat, fwd, self.ego.x, self.ego.y, self.ego.yaw)
                sign_out = 1.0 if lat >= 0.0 else -1.0
                px0, py0 = ego_to_world(lat + sign_out * 1.4, fwd + 3.7, self.ego.x, self.ego.y, self.ego.yaw)
                px1, py1 = ego_to_world(lat - sign_out * 3.8, fwd + 3.7, self.ego.x, self.ego.y, self.ego.yaw)
                near_obs = any(math.hypot(ox - o.x, oy - o.y) < 6.5 for o in self.obstacles)
                if (
                    abs(ox) < limit
                    and abs(oy) < limit
                    and not near_obs
                    and not any(b.contains_point(ox, oy, margin=1.3) for b in self.buildings)
                ):
                    ped_obs_pair_x = (ox, oy, px0, py0, px1, py1)
                    break
            if ped_obs_pair_x is not None:
                break

        if ped_obs_pair_x is None:
            ox, oy = ego_to_world(1.8, 13.5, self.ego.x, self.ego.y, self.ego.yaw)
            px0, py0 = ego_to_world(3.2, 17.0, self.ego.x, self.ego.y, self.ego.yaw)
            px1, py1 = ego_to_world(-1.8, 17.0, self.ego.x, self.ego.y, self.ego.yaw)
        else:
            ox, oy, px0, py0, px1, py1 = ped_obs_pair_x

        obs = CityObstacle(
            gt_id=self._next_obs_id,
            cls_name="van",
            x=ox,
            y=oy,
            yaw=self.ego.yaw,
            width=1.90,
            length=4.60,
            height=1.75,
            color_bgr=(65, 115, 175),
        )
        self._next_obs_id += 1

        ped = CityPedestrian(
            gt_id=self._next_ped_id,
            waypoints=[(px0, py0), (px1, py1)],
            speed=1.65,
            mode="ghost_peek",
            triggered=True,
            jacket_bgr=(35, 195, 255),
        )
        self._next_ped_id += 1

        # Keep bounded dynamic spawns so interactive sessions stay at smooth FPS
        if self._dynamic_ghost_count >= 4:
            # Replace oldest dynamically appended pair
            del self.obstacles[-1]
            del self.pedestrians[-1]
        else:
            self._dynamic_ghost_count += 1

        self.obstacles.append(obs)
        self.pedestrians.append(ped)
        return ped
