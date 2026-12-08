"""Unit tests for Module 2/4A PoC: Obstacle anchoring, P->L->E, re-association, timeout, and DORMANT (A5, C1-C7)."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from pocs.common.contracts import CameraCalibration, ObjDetection, PedDetection
from pocs.poc_02_geometry.ipm import PinholeIPM
from pocs.poc_03_shadow.shadow import compute_blind_shadow
from pocs.poc_04_latent.latent import LatentPedestrianManager
from pocs.poc_04_latent.obstacle_tracker import EnhancedPedestrianTracker, ObstacleTracker

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "camera_sim.yaml"


def _make_car_det(ipm: PinholeIPM, x_c: float, y_near: float) -> ObjDetection:
    w, l, h = 1.85, 4.50, 1.50
    corners = np.array(
        [
            [x_c - w / 2, y_near, 0.0],
            [x_c + w / 2, y_near, 0.0],
            [x_c + w / 2, y_near + l, 0.0],
            [x_c - w / 2, y_near + l, 0.0],
            [x_c - w / 2, y_near, h],
            [x_c + w / 2, y_near, h],
            [x_c + w / 2, y_near + l, h],
            [x_c - w / 2, y_near + l, h],
        ]
    )
    uv, _ = ipm.project_points_3d_to_pixel(corners)
    bbox = np.array([np.min(uv[:, 0]), np.min(uv[:, 1]), np.max(uv[:, 0]), np.max(uv[:, 1])], dtype=np.float64)
    return ObjDetection(det_id=1, cls_name="car", bbox_px=bbox, score=0.95, sim_gt_id=1)


def _make_ped_det(ipm: PinholeIPM, x: float, y: float, conf: float = 0.92, p_cross: float = 0.85) -> PedDetection:
    pts3 = np.array([[x, y, z] for z in np.linspace(1.65, 0.0, 17)], dtype=np.float64)
    pts3[5, 0] -= 0.18
    pts3[6, 0] += 0.18
    pts3[15, 0] -= 0.10
    pts3[16, 0] += 0.10
    pts3[15, 2] = 0.02
    pts3[16, 2] = 0.02
    uv, _ = ipm.project_points_3d_to_pixel(pts3)
    kps_px = np.column_stack([uv[:, 0], uv[:, 1], np.full(17, conf)])
    kps_norm = kps_px.copy()
    kps_norm[:, 0] /= ipm.calib.width
    kps_norm[:, 1] /= ipm.calib.height
    half_w = 0.25 * ipm.calib.fx / max(y, 1.0)
    cx = 0.5 * float(np.min(uv[:, 0]) + np.max(uv[:, 0]))
    bbox = np.array([cx - half_w, np.min(uv[:, 1]) - 2.0, cx + half_w, np.max(uv[:, 1]) + 1.0], dtype=np.float64)
    return PedDetection(det_id=1, bbox_px=bbox, score=conf, kps_px=kps_px, kps_norm=kps_norm, sim_p_cross=p_cross, sim_gt_id=1)


class TestLatentPedestrian(unittest.TestCase):
    def setUp(self) -> None:
        self.calib = CameraCalibration.from_yaml(CFG_PATH)
        self.ipm = PinholeIPM(self.calib)

    def _run_step(self, ped_tracker, obs_tracker, latent_mgr, dets_p, dets_o, ts, v_ego):
        obstacles = obs_tracker.update(dets_o, self.ipm, ts, v_ego)
        tracks = ped_tracker.update(dets_p, self.ipm, ts, v_ego)
        shadows = []
        for obs in obstacles:
            sh = compute_blind_shadow(obs.obstacle_id, obs.footprint_bev)
            if sh is not None:
                obs.corner_C_bev = sh.corner_C_bev
                shadows.append(sh)
        latent = latent_mgr.update(tracks, obstacles, shadows, ts, v_ego, ped_tracker, obs_tracker)
        return tracks, obstacles, shadows, latent

    def test_c1_no_false_latent_when_unoccluded(self) -> None:
        ped_t = EnhancedPedestrianTracker()
        obs_t = ObstacleTracker()
        lat_m = LatentPedestrianManager()

        v_ego = 7.0
        for i in range(40):
            ts = i / 30.0
            car = _make_car_det(self.ipm, 2.8, 30.0 - v_ego * ts)
            ped = _make_ped_det(self.ipm, -2.5, 25.0 - v_ego * ts)
            _, _, _, latent = self._run_step(ped_t, obs_t, lat_m, [ped], [car], ts, v_ego)
            self.assertEqual(len(latent), 0)

    def test_a5_c2_c3_c5_c7_ghost_peek_lifecycle(self) -> None:
        ped_t = EnhancedPedestrianTracker()
        obs_t = ObstacleTracker()
        lat_m = LatentPedestrianManager()

        v_ego = 8.3333  # 30 km/h
        car_x, car_y0 = 2.55, 30.0
        ped_x0, ped_y0, ped_vx = 5.0, 35.5, -1.7

        created_latent = False
        reemerged_ids = []
        exit_errs = []
        t_exit_errs = []
        extrap_ades = []
        anchor_drifts = []
        last_l = None
        last_l_ts = None

        for i in range(110):
            ts = i / 30.0
            car_y = car_y0 - v_ego * ts
            ped_x = ped_x0 + ped_vx * ts
            ped_y = ped_y0 - v_ego * ts
            if ped_y <= 3.0 or car_y <= 3.0:
                break

            car = _make_car_det(self.ipm, car_x, car_y)
            # Pedestrian occluded while inside car shadow (between X_right_shadow and X_left_shadow)
            x_left_sh = 1.625 * (ped_y / (car_y + 4.5))
            x_right_sh = 3.475 * (ped_y / car_y)
            is_occluded = (x_left_sh <= ped_x <= x_right_sh)
            dets_p = [] if is_occluded else [_make_ped_det(self.ipm, ped_x, ped_y)]

            tracks, obstacles, _, latent = self._run_step(ped_t, obs_t, lat_m, dets_p, [car], ts, v_ego)

            if latent:
                created_latent = True
                l0 = latent[0]
                if l0.status == "ACTIVE":
                    last_l = l0
                    last_l_ts = ts
                    err_pos = math.hypot(l0.L_current_bev[0] - ped_x, l0.L_current_bev[1] - ped_y)
                    extrap_ades.append(err_pos)
                    if last_l_ts is not None and i > 0:
                        anchor_drifts.append(abs(l0.L_current_bev[1] - ped_y))

            if not is_occluded and created_latent:
                active = [t for t in tracks if t.time_since_update == 0 and t.status == "ACTIVE"]
                if active:
                    reemerged_ids.append(active[0].track_id)
                    if last_l is not None and last_l.exit_point_E is not None:
                        dt_re = ts - last_l_ts
                        e_now_y = last_l.exit_point_E[1] - v_ego * dt_re
                        exit_errs.append(math.hypot(last_l.exit_point_E[0] - ped_x, e_now_y - ped_y))
                        t_exit_errs.append(abs(last_l.t_exit - dt_re))
                        last_l = None
                    # Verify obstacle has_person cleared on re-emergence
                    self.assertFalse(obstacles[0].has_person)

        self.assertTrue(created_latent)
        self.assertGreater(len(reemerged_ids), 0)
        self.assertEqual(len(set(reemerged_ids)), 1, f"C3 ID switched: {reemerged_ids}")
        self.assertLess(float(np.mean(extrap_ades)), 0.8)  # C2 ADE < 0.8m
        self.assertLess(max(anchor_drifts), 0.5)            # A5 drift < 0.5m at 30 km/h
        self.assertLess(exit_errs[0], 0.5)                  # C5 E error < 0.5m
        self.assertLess(t_exit_errs[0], 0.5)                # C7 t_exit error < 0.5s

    def test_c4_timeout_deletes_latent(self) -> None:
        ped_t = EnhancedPedestrianTracker()
        obs_t = ObstacleTracker()
        lat_m = LatentPedestrianManager(max_occlusion_s=2.5)

        v_ego = 3.0
        for i in range(110):
            ts = i / 30.0
            car_y = 25.0 - v_ego * ts
            car = _make_car_det(self.ipm, 2.55, car_y)
            # Visible for 8 frames walking leftward, then stays permanently behind car
            if i < 8:
                dets_p = [_make_ped_det(self.ipm, 4.4 - 1.2 * ts, 29.5 - v_ego * ts)]
            else:
                dets_p = []
            _, obstacles, _, latent = self._run_step(ped_t, obs_t, lat_m, dets_p, [car], ts, v_ego)
            if ts > 2.9:
                self.assertEqual(len(latent), 0)
                self.assertFalse(obstacles[0].has_person)

    def test_c6_dormant_when_walking_away(self) -> None:
        ped_t = EnhancedPedestrianTracker()
        obs_t = ObstacleTracker()
        lat_m = LatentPedestrianManager()

        v_ego = 6.0
        saw_dormant = False
        for i in range(40):
            ts = i / 30.0
            car_y = 24.0 - v_ego * ts
            ped_x = 1.1 + 1.5 * ts
            ped_y = 29.5 - v_ego * ts
            car = _make_car_det(self.ipm, 2.8, car_y)
            dets_p = [_make_ped_det(self.ipm, ped_x, ped_y, p_cross=0.1)] if ped_x < 1.8 else []
            _, obstacles, _, latent = self._run_step(ped_t, obs_t, lat_m, dets_p, [car], ts, v_ego)
            for l in latent:
                self.assertEqual(l.status, "DORMANT")
                self.assertEqual(l.t2_level, "none")
                self.assertTrue(obstacles[0].has_person)
                saw_dormant = True
        self.assertTrue(saw_dormant)


if __name__ == "__main__":
    unittest.main()
