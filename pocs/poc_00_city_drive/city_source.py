"""FrameSource adapter exposing the interactive 3D drivable city as RawFramePackets."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from pocs.common.contracts import (
    CameraCalibration,
    ObjDetection,
    PedDetection,
    RawFramePacket,
    SimGroundTruth,
)
from pocs.common.frame_source import FrameSource
from pocs.poc_00_city_drive.city_renderer import project_clipped_poly, render_city_frame
from pocs.poc_00_city_drive.city_world import (
    CityPedestrian,
    CityWorld,
    ego_to_world,
    world_vec_to_ego,
    world_xy_to_ego,
)
from pocs.poc_02_geometry.ipm import PinholeIPM


class City3DSource(FrameSource):
    """Generates live camera images, mock pose/object detections, and ground truth from CityWorld."""

    def __init__(
        self,
        world: Optional[CityWorld] = None,
        calib_path: str = "configs/camera_sim.yaml",
        dt: float = 0.05,
        expose_speed: bool = True,
        expose_calib: bool = True,
    ) -> None:
        self.world: CityWorld = world or CityWorld()
        self.base_calib: CameraCalibration = CameraCalibration.from_yaml(calib_path)
        self.dt: float = float(dt)
        self.expose_speed: bool = bool(expose_speed)
        self.expose_calib: bool = bool(expose_calib)
        self._frame_idx: int = 0
        self._throttle: float = 0.0
        self._brake: float = 0.0
        self._steer_dir: float = 0.0

    def set_controls(self, throttle: float, brake: float, steer_dir: float) -> None:
        self._throttle = float(throttle)
        self._brake = float(brake)
        self._steer_dir = float(steer_dir)

    def spawn_ghost_peek(self) -> CityPedestrian:
        return self.world.spawn_ghost_peek_ahead()

    def reset(self) -> None:
        self.world.reset()
        self._frame_idx = 0
        self._throttle = 0.0
        self._brake = 0.0
        self._steer_dir = 0.0

    def close(self) -> None:
        pass

    def _bbox_from_ego_box(
        self,
        corners_ego: np.ndarray,
        ipm: PinholeIPM,
        calib: CameraCalibration,
    ) -> Optional[np.ndarray]:
        pts_cam = (corners_ego - ipm.cam_origin_veh) @ ipm.R_veh_to_cam.T
        in_front = pts_cam[:, 2] >= 0.65
        num_front = int(np.sum(in_front))
        if num_front < 4:
            return None

        if num_front == 8:
            uv, valid = ipm.project_points_3d_to_pixel(corners_ego)
            if not np.all(valid):
                return None
            pts_2d = uv
        else:
            faces = [
                (0, 1, 2, 3),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            ]
            collected = []
            for idxs in faces:
                poly = project_clipped_poly(corners_ego[list(idxs)], ipm, z_near=0.65)
                if poly is not None:
                    collected.append(poly.astype(np.float64))
            if not collected:
                return None
            pts_2d = np.vstack(collected)

        w, h = float(calib.width), float(calib.height)
        x1 = float(np.min(pts_2d[:, 0]))
        y1 = float(np.min(pts_2d[:, 1]))
        x2 = float(np.max(pts_2d[:, 0]))
        y2 = float(np.max(pts_2d[:, 1]))
        if x2 < 0.0 or x1 > w or y2 < 0.0 or y1 > h:
            return None
        bbox = np.array(
            [max(0.0, x1), max(0.0, y1), min(w - 1.0, x2), min(h - 1.0, y2)],
            dtype=np.float64,
        )
        if bbox[2] - bbox[0] < 8.0 or bbox[3] - bbox[1] < 8.0:
            return None
        return bbox

    def _generate_mock_detections(
        self,
        calib: CameraCalibration,
    ) -> Tuple[List[PedDetection], List[ObjDetection]]:
        ipm = PinholeIPM(calib)
        ex, ey, eyaw = self.world.ego.x, self.world.ego.y, self.world.ego.yaw
        cam_wx, cam_wy = ego_to_world(
            float(ipm.cam_origin_veh[0]),
            float(ipm.cam_origin_veh[1]),
            ex,
            ey,
            eyaw,
        )
        cam_world = np.array([cam_wx, cam_wy, float(ipm.cam_origin_veh[2])], dtype=np.float64)
        w, h = float(calib.width), float(calib.height)

        det_objs: List[ObjDetection] = []
        for idx, obs in enumerate(self.world.obstacles):
            xc, yc = obs.center_ego(ex, ey, eyaw)
            if yc <= 1.2 or math.hypot(xc, yc) > 75.0:
                continue
            mid_pt = np.array([obs.x, obs.y, 0.5 * obs.height], dtype=np.float64)
            top_pt = np.array([obs.x, obs.y, 0.9 * obs.height], dtype=np.float64)
            blocked_by_bld = any(
                b.ray_hits_box_world(cam_world, mid_pt) and b.ray_hits_box_world(cam_world, top_pt)
                for b in self.world.buildings
            )
            if blocked_by_bld:
                continue

            corners_ego = obs.corners_3d_ego(ex, ey, eyaw)
            bbox = self._bbox_from_ego_box(corners_ego, ipm, calib)
            if bbox is None:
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
            px_e, py_e = world_xy_to_ego(ped.x, ped.y, ex, ey, eyaw)
            if py_e <= 0.8 or math.hypot(px_e, py_e) > 58.0:
                continue

            kps3_world = ped.skeleton_3d_world()
            kps3_ego = ped.skeleton_3d_ego(ex, ey, eyaw)
            uv, valid = ipm.project_points_3d_to_pixel(kps3_ego)
            if not np.any(valid):
                continue

            confs = np.zeros(17, dtype=np.float64)
            for j in range(17):
                if not valid[j]:
                    confs[j] = 0.0
                    continue
                occluded = any(
                    b.ray_hits_box_world(cam_world, kps3_world[j]) for b in self.world.buildings
                ) or any(
                    obs.ray_hits_box_world(cam_world, kps3_world[j]) for obs in self.world.obstacles
                )
                confs[j] = 0.05 if occluded else 0.92

            visible_mask = valid & (confs >= 0.30)
            if int(np.sum(visible_mask)) < 6:
                continue

            vis_uv = uv[visible_mask]
            raw_w = float(np.max(vis_uv[:, 0]) - np.min(vis_uv[:, 0]))
            target_w = 0.50 * calib.fx / max(py_e, 1.0)
            cx_vis = 0.5 * float(np.min(vis_uv[:, 0]) + np.max(vis_uv[:, 0]))
            half_w = 0.5 * max(raw_w + 2.0, target_w)
            x1 = cx_vis - half_w
            x2 = cx_vis + half_w
            y1 = float(np.min(vis_uv[:, 1])) - max(2.0, 0.08 * calib.fy / max(py_e, 1.0))
            y2 = float(np.max(vis_uv[:, 1])) + 1.5
            if x2 < 0.0 or x1 > w or y2 < 0.0 or y1 > h:
                continue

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
            if mean_conf < 0.30 or spread_x <= 3.0 or spread_y <= 8.0:
                continue

            det_poses.append(
                PedDetection(
                    det_id=idx + 1,
                    bbox_px=bbox,
                    score=min(0.98, max(0.50, mean_conf)),
                    kps_px=kps_px,
                    kps_norm=kps_norm,
                    is_reliable_size=(bbox[3] - bbox[1]) >= 25.0,
                    sim_p_cross=ped.p_cross_at(),
                    sim_gt_id=ped.gt_id,
                )
            )

        return det_poses, det_objs

    def read(self) -> Optional[RawFramePacket]:
        calib = self.base_calib
        frame_bgr = render_city_frame(self.world, calib)
        det_pose, det_obj = self._generate_mock_detections(calib)

        ex, ey, eyaw = self.world.ego.x, self.world.ego.y, self.world.ego.yaw
        gt_peds = []
        for ped in self.world.pedestrians:
            px_e, py_e = world_xy_to_ego(ped.x, ped.y, ex, ey, eyaw)
            vx_e, vy_e = world_vec_to_ego(ped.vx, ped.vy, eyaw)
            gt_peds.append(
                {
                    "gt_id": ped.gt_id,
                    "pos_bev": (px_e, py_e),
                    "vel_world": (vx_e, vy_e),
                    "p_cross": ped.p_cross_at(),
                }
            )

        gt_obs = []
        for obs in self.world.obstacles:
            xc_e, yc_e = obs.center_ego(ex, ey, eyaw)
            gt_obs.append(
                {
                    "gt_id": obs.gt_id,
                    "cls_name": obs.cls_name,
                    "pos_bev": (xc_e, yc_e),
                    "footprint_bev": obs.footprint_gt_bev(ex, ey, eyaw),
                    "corner_C_bev": obs.corner_c_ego(ex, ey, eyaw),
                }
            )

        pkt = RawFramePacket(
            frame_idx=self._frame_idx,
            frame_ts=self.world.t,
            frame_bgr=frame_bgr,
            v_ego=self.world.ego.speed if self.expose_speed else None,
            camera_calib=calib if self.expose_calib else None,
            pitch_delta_rad=0.0,
            mock_det_pose=det_pose,
            mock_det_obj=det_obj,
            ground_truth=SimGroundTruth(
                pedestrians=gt_peds,
                obstacles=gt_obs,
                ego_y_world=self.world.ego.y,
                ego_speed=float(self.world.ego.speed),
                pitch_true_rad=calib.pitch_rad,
                road_slope=0.0,
                scenario_name="city_drive",
            ),
        )

        self._frame_idx += 1
        self.world.step(self._throttle, self._brake, self._steer_dir, self.dt)
        return pkt
