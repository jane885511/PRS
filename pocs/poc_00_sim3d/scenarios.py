"""Pre-built 3D validation scenarios and Sim3DSource FrameSource (docs/04 verification matrix)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from pocs.common.contracts import (
    CameraCalibration,
    ObjDetection,
    PedDetection,
    RawFramePacket,
    SimGroundTruth,
)
from pocs.common.frame_source import FrameSource
from pocs.poc_00_sim3d.renderer import render_world_frame
from pocs.poc_00_sim3d.scene import SimObstacle, SimPedestrian, SimWorld
from pocs.poc_02_geometry.ipm import PinholeIPM

SCENARIO_NAMES: List[str] = [
    "1_ghost_peek_t2",
    "2_curbside_blind_t3",
    "3_dormant_away",
    "4_obstacle_corridor_t1",
    "5_far_high_intent",
    "6_curb_occlusion_a3",
    "7_slope_and_pitch_a2_a6",
]


def build_scenario(name: str) -> SimWorld:
    """Create a deterministic SimWorld matching one of the 7 verification scenarios."""
    if name == "1_ghost_peek_t2":
        return SimWorld(
            scenario_name=name,
            v_ego=7.0,
            duration_s=3.45,
            obstacles=[
                SimObstacle(
                    gt_id=1,
                    cls_name="car",
                    x_center=2.55,
                    y_near=25.0,
                    width=1.85,
                    length=4.50,
                    height=1.50,
                    color_bgr=(150, 95, 55),
                )
            ],
            pedestrians=[
                SimPedestrian(
                    gt_id=1,
                    x_start=5.00,
                    y_start=30.5,
                    vx=-1.60,
                    vy=0.0,
                    p_cross_base=0.90,
                )
            ],
        )

    if name == "2_curbside_blind_t3":
        return SimWorld(
            scenario_name=name,
            v_ego=8.333,
            duration_s=1.9,
            obstacles=[
                SimObstacle(
                    gt_id=1,
                    cls_name="car",
                    x_center=2.425,  # X_min = 1.50m -> d_lateral = 0.30m < 0.5m (D6)
                    y_near=18.0,
                    width=1.85,
                    length=4.50,
                    height=1.50,
                    color_bgr=(70, 120, 165),
                )
            ],
            pedestrians=[],
        )

    if name == "3_dormant_away":
        return SimWorld(
            scenario_name=name,
            v_ego=7.0,
            duration_s=2.8,
            obstacles=[
                SimObstacle(
                    gt_id=1,
                    cls_name="car",
                    x_center=2.80,
                    y_near=24.0,
                    width=1.85,
                    length=4.50,
                    height=1.50,
                    color_bgr=(120, 120, 80),
                )
            ],
            pedestrians=[
                SimPedestrian(
                    gt_id=1,
                    x_start=1.10,
                    y_start=29.5,
                    vx=1.50,  # walks rightward into sidewalk away from lane (C6 DORMANT)
                    vy=0.0,
                    p_cross_base=0.10,
                )
            ],
        )

    if name == "4_obstacle_corridor_t1":
        return SimWorld(
            scenario_name=name,
            v_ego=8.333,
            duration_s=2.5,
            obstacles=[
                SimObstacle(
                    gt_id=1,
                    cls_name="car",
                    x_center=0.15,  # inside ego corridor |X| <= 1.2m (F5)
                    y_near=25.0,
                    width=1.85,
                    length=4.50,
                    height=1.50,
                    color_bgr=(60, 70, 175),
                )
            ],
            pedestrians=[],
        )

    if name == "5_far_high_intent":
        return SimWorld(
            scenario_name=name,
            v_ego=4.0,
            duration_s=2.5,
            obstacles=[],
            pedestrians=[
                SimPedestrian(
                    gt_id=1,
                    x_start=3.20,
                    y_start=28.0,
                    vx=-0.20,
                    vy=0.15,
                    p_cross_base=0.85,  # high intent, far TTC > 5s (F2)
                )
            ],
        )

    if name == "6_curb_occlusion_a3":
        return SimWorld(
            scenario_name=name,
            v_ego=6.0,
            duration_s=2.0,
            curb_clip_ratio=0.28,
            obstacles=[
                SimObstacle(
                    gt_id=1,
                    cls_name="truck",
                    x_center=2.60,
                    y_near=20.0,
                    width=2.40,
                    length=7.00,
                    height=3.00,
                    color_bgr=(90, 110, 130),
                )
            ],
            pedestrians=[
                SimPedestrian(
                    gt_id=1,
                    x_start=-1.80,
                    y_start=18.0,
                    vx=0.20,
                    vy=0.0,
                    p_cross_base=0.40,
                )
            ],
        )

    if name == "7_slope_and_pitch_a2_a6":
        return SimWorld(
            scenario_name=name,
            v_ego=5.0,
            duration_s=2.0,
            road_slope=0.03,  # 3% grade (A2)
            pitch_osc_amp_rad=math.radians(0.25),  # suspension vibration (A6 core < 1.5m)
            pitch_osc_hz=0.5,
            obstacles=[
                SimObstacle(
                    gt_id=1,
                    cls_name="car",
                    x_center=2.60,
                    y_near=18.0,
                    width=1.85,
                    length=4.50,
                    height=1.50,
                )
            ],
            pedestrians=[
                SimPedestrian(
                    gt_id=1,
                    x_start=-1.80,
                    y_start=18.0,
                    vx=0.40,
                    vy=0.0,
                    p_cross_base=0.55,
                )
            ],
        )

    raise ValueError(f"Unknown scenario '{name}'. Expected one of {SCENARIO_NAMES}.")


class Sim3DSource(FrameSource):
    """FrameSource generating 3D perspective frames, ray-occluded detections, and ground truth."""

    def __init__(
        self,
        scenario_name: str = "1_ghost_peek_t2",
        calib: Optional[CameraCalibration] = None,
        seed: int = 42,
    ) -> None:
        self.scenario_name = scenario_name
        default_cfg = Path(__file__).resolve().parents[2] / "configs" / "camera_sim.yaml"
        self.base_calib = calib if calib is not None else CameraCalibration.from_yaml(default_cfg)
        self.expose_calib = True  # Set False to simulate uncalibrated Degraded Geometry Mode (F7)
        self.expose_speed = True  # Set False to simulate missing v_ego Intent Mode (F6)
        self.world = build_scenario(scenario_name)
        self._rng = np.random.default_rng(seed)
        self._frame_idx = 0

    def switch_scenario(self, scenario_name: str) -> None:
        self.scenario_name = scenario_name
        self.reset()

    def reset(self) -> None:
        self.world = build_scenario(self.scenario_name)
        self._frame_idx = 0

    def close(self) -> None:
        pass

    def _generate_mock_detections(
        self,
        true_calib: CameraCalibration,
    ) -> Tuple[List[PedDetection], List[ObjDetection]]:
        ipm = PinholeIPM(true_calib)
        w, h = float(true_calib.width), float(true_calib.height)
        cam_origin = np.array([0.0, true_calib.y_cam_offset, true_calib.height_m], dtype=np.float64)
        noise = self.world.pixel_noise_std

        det_objs: List[ObjDetection] = []
        for idx, obs in enumerate(self.world.obstacles):
            corners = obs.corners_3d_ego(self.world.ego_y, self.world.t, self.world.road_slope)
            uv, valid = ipm.project_points_3d_to_pixel(corners)
            if not np.all(valid):
                continue
            x1 = float(np.min(uv[:, 0]))
            y1 = float(np.min(uv[:, 1]))
            x2 = float(np.max(uv[:, 0]))
            y2 = float(np.max(uv[:, 1]))
            if x2 < 0 or x1 > w or y2 < 0 or y1 > h:
                continue
            if self.world.curb_clip_ratio > 0.0:
                y2 = y2 - self.world.curb_clip_ratio * (y2 - y1)
            if noise > 0.0:
                x1 += float(self._rng.normal(0.0, noise))
                y1 += float(self._rng.normal(0.0, noise))
                x2 += float(self._rng.normal(0.0, noise))
                y2 += float(self._rng.normal(0.0, noise))
            bbox = np.array(
                [max(0.0, x1), max(0.0, y1), min(w - 1.0, x2), min(h - 1.0, y2)],
                dtype=np.float64,
            )
            if bbox[2] - bbox[0] < 4.0 or bbox[3] - bbox[1] < 4.0:
                continue
            det_objs.append(
                ObjDetection(
                    det_id=idx + 1,
                    cls_name=obs.cls_name,
                    bbox_px=bbox,
                    score=0.95,
                    stale=False,
                    sim_gt_id=obs.gt_id,
                )
            )

        det_poses: List[PedDetection] = []
        for idx, ped in enumerate(self.world.pedestrians):
            _, yp = ped.pos_ego(self.world.ego_y, self.world.t)
            if yp <= 0.5:
                continue
            kps3 = ped.skeleton_3d_ego(self.world.ego_y, self.world.t, self.world.road_slope)
            uv, valid = ipm.project_points_3d_to_pixel(kps3)
            if not np.any(valid):
                continue

            confs = np.zeros(17, dtype=np.float64)
            for j in range(17):
                if not valid[j]:
                    confs[j] = 0.0
                    continue
                occluded = any(
                    obs.ray_hits_box(cam_origin, kps3[j], self.world.ego_y, self.world.t, self.world.road_slope)
                    for obs in self.world.obstacles
                )
                confs[j] = 0.05 if occluded else 0.92

            visible_mask = valid & (confs >= 0.30)
            num_vis = int(np.sum(visible_mask))
            # Fully or overwhelmingly occluded behind obstacle -> missed by detector
            if num_vis < 6:
                continue

            vis_uv = uv[visible_mask]
            raw_w = float(np.max(vis_uv[:, 0]) - np.min(vis_uv[:, 0]))
            target_w = 0.50 * true_calib.fx / max(yp, 1.0)
            cx_vis = 0.5 * float(np.min(vis_uv[:, 0]) + np.max(vis_uv[:, 0]))
            half_w = 0.5 * max(raw_w + 2.0, target_w)
            x1 = cx_vis - half_w
            x2 = cx_vis + half_w
            y1 = float(np.min(vis_uv[:, 1])) - max(2.0, 0.08 * true_calib.fy / max(yp, 1.0))
            y2 = float(np.max(vis_uv[:, 1])) + 1.5
            if self.world.curb_clip_ratio > 0.0:
                y2 = y2 - self.world.curb_clip_ratio * (y2 - y1)
                confs[15] = 0.05
                confs[16] = 0.05

            if x2 < 0 or x1 > w or y2 < 0 or y1 > h:
                continue

            if noise > 0.0:
                uv = uv + self._rng.normal(0.0, noise, size=uv.shape)
                x1 += float(self._rng.normal(0.0, noise))
                y1 += float(self._rng.normal(0.0, noise))
                x2 += float(self._rng.normal(0.0, noise))
                y2 += float(self._rng.normal(0.0, noise))

            kps_px = np.column_stack([uv[:, 0], uv[:, 1], confs])
            kps_norm = kps_px.copy()
            kps_norm[:, 0] /= w
            kps_norm[:, 1] /= h
            bbox = np.array(
                [max(0.0, x1), max(0.0, y1), min(w - 1.0, x2), min(h - 1.0, y2)],
                dtype=np.float64,
            )
            mean_conf = float(np.mean(confs))
            spread_x = float(np.max(vis_uv[:, 0]) - np.min(vis_uv[:, 0]))
            spread_y = float(np.max(vis_uv[:, 1]) - np.min(vis_uv[:, 1]))
            if mean_conf < 0.30 or spread_x <= 5.0 or spread_y <= 5.0:
                continue

            det_poses.append(
                PedDetection(
                    det_id=idx + 1,
                    bbox_px=bbox,
                    score=min(0.98, max(0.50, mean_conf)),
                    kps_px=kps_px,
                    kps_norm=kps_norm,
                    is_reliable_size=(bbox[3] - bbox[1]) >= 25.0,
                    sim_p_cross=ped.p_cross_at(self.world.t),
                    sim_gt_id=ped.gt_id,
                )
            )

        return det_poses, det_objs

    def read(self) -> Optional[RawFramePacket]:
        if self.world.t >= self.world.duration_s:
            return None

        pitch_delta = self.world.current_pitch_delta()
        true_calib = self.base_calib.with_pitch_delta(pitch_delta)
        frame_bgr = render_world_frame(self.world, true_calib)
        det_pose, det_obj = self._generate_mock_detections(true_calib)

        gt_peds = []
        for ped in self.world.pedestrians:
            px, py = ped.pos_ego(self.world.ego_y, self.world.t)
            vx, vy = ped.active_velocity(self.world.t)
            gt_peds.append(
                {
                    "gt_id": ped.gt_id,
                    "pos_bev": (px, py),
                    "vel_world": (vx, vy),
                    "p_cross": ped.p_cross_at(self.world.t),
                }
            )
        gt_obs = []
        for obs in self.world.obstacles:
            xc, yc = obs.center_ego(self.world.ego_y, self.world.t)
            x1, x2, y1, y2 = obs.bounds_ego(self.world.ego_y, self.world.t)
            corner_c = (x1, y2) if xc >= 0.0 else (x2, y2)
            gt_obs.append(
                {
                    "gt_id": obs.gt_id,
                    "cls_name": obs.cls_name,
                    "pos_bev": (xc, yc),
                    "footprint_bev": obs.footprint_gt_bev(self.world.ego_y, self.world.t),
                    "corner_C_bev": corner_c,
                }
            )

        v_ego_out = self.world.v_ego if self.expose_speed else None
        calib_out = self.base_calib if self.expose_calib else None

        pkt = RawFramePacket(
            frame_idx=self._frame_idx,
            frame_ts=self.world.t,
            frame_bgr=frame_bgr,
            v_ego=v_ego_out,
            camera_calib=calib_out,
            pitch_delta_rad=pitch_delta,
            mock_det_pose=det_pose,
            mock_det_obj=det_obj,
            ground_truth=SimGroundTruth(
                pedestrians=gt_peds,
                obstacles=gt_obs,
                ego_y_world=self.world.ego_y,
                ego_speed=float(self.world.v_ego or 0.0),
                pitch_true_rad=true_calib.pitch_rad,
                road_slope=self.world.road_slope,
                scenario_name=self.world.scenario_name,
            ),
        )

        self._frame_idx += 1
        self.world.step()
        return pkt
