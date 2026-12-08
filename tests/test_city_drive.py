"""Unit and end-to-end tests for pocs/poc_00_city_drive."""

from __future__ import annotations

import math
import unittest

import numpy as np

from pocs.common.contracts import CameraCalibration
from pocs.poc_00_city_drive.city_renderer import clip_poly_near_plane, project_clipped_poly
from pocs.poc_00_city_drive.city_source import City3DSource
from pocs.poc_00_city_drive.city_world import CityBuilding, CityWorld, EgoVehicle, world_to_ego
from pocs.poc_00_city_drive.run_city import CityDriveController
from pocs.poc_00_sim3d.pipeline_sim import SimRiskPipeline
from pocs.poc_02_geometry.ipm import PinholeIPM


class TestCityDrive(unittest.TestCase):
    def test_ego_kinematics_and_building_collision(self) -> None:
        ego = EgoVehicle(x=0.0, y=0.0, yaw=0.0, speed=0.0)
        for _ in range(20):
            ego.step(throttle=1.0, brake=0.0, steer_dir=0.0, dt=0.05)
        self.assertGreater(ego.speed, 3.0)
        self.assertGreater(ego.y, 1.5)
        self.assertAlmostEqual(ego.x, 0.0, places=5)

        # Turn right while moving
        for _ in range(15):
            ego.step(throttle=0.5, brake=0.0, steer_dir=1.0, dt=0.05)
        self.assertGreater(ego.yaw, 0.1)
        self.assertGreater(ego.x, 0.2)

        # Full brake stops cleanly without overshoot into reverse
        for _ in range(30):
            ego.step(throttle=0.0, brake=1.0, steer_dir=0.0, dt=0.05)
        self.assertAlmostEqual(ego.speed, 0.0, places=5)

        # Building collision push-out prevents tunneling inside AABB
        bld = CityBuilding(bld_id=99, x_min=5.0, x_max=20.0, y_min=5.0, y_max=20.0, height=15.0)
        ego_col = EgoVehicle(x=3.5, y=12.0, yaw=0.5 * math.pi, speed=8.0)
        for _ in range(20):
            ego_col.step(throttle=1.0, brake=0.0, steer_dir=0.0, dt=0.05, buildings=[bld])
        inside = (
            bld.x_min - ego_col.radius < ego_col.x < bld.x_max + ego_col.radius
            and bld.y_min - ego_col.radius < ego_col.y < bld.y_max + ego_col.radius
        )
        self.assertFalse(inside)
        self.assertLessEqual(ego_col.x, bld.x_min - ego_col.radius + 1e-6)
        self.assertEqual(ego_col.speed, 0.0)

    def test_world_to_ego_and_near_plane_clipping(self) -> None:
        # Facing North (yaw=0): point at (3, 12) relative to (1, 2) -> (2, 10)
        p_north = world_to_ego(np.array([3.0, 12.0, 1.0]), ego_x=1.0, ego_y=2.0, ego_yaw=0.0)
        np.testing.assert_allclose(p_north, [2.0, 10.0, 1.0], atol=1e-6)

        # Facing East (yaw=+pi/2): North-offset point is to the LEFT (-x_ego), East-offset is FORWARD (+y_ego)
        p_east = world_to_ego(np.array([11.0, 4.0, 1.0]), ego_x=1.0, ego_y=2.0, ego_yaw=0.5 * math.pi)
        np.testing.assert_allclose(p_east, [-2.0, 10.0, 1.0], atol=1e-6)

        # Near-plane clipping on quad straddling camera plane z_c = 0
        calib = CameraCalibration.from_yaml("configs/camera_sim.yaml")
        ipm = PinholeIPM(calib)
        straddling_ego = np.array(
            [
                [-4.0, -3.0, 0.0],
                [4.0, -3.0, 0.0],
                [4.0, 12.0, 0.0],
                [-4.0, 12.0, 0.0],
            ],
            dtype=np.float64,
        )
        poly = project_clipped_poly(straddling_ego, ipm, z_near=0.6)
        self.assertIsNotNone(poly)
        assert poly is not None
        self.assertGreaterEqual(len(poly), 3)
        self.assertTrue(np.all(np.isfinite(poly)))

        # Fully behind camera -> returns empty
        behind_cam = np.array(
            [
                [-1.0, -1.0, -5.0],
                [1.0, -1.0, -5.0],
                [1.0, 1.0, -2.0],
                [-1.0, 1.0, -2.0],
            ],
            dtype=np.float64,
        )
        self.assertEqual(len(clip_poly_near_plane(behind_cam, z_near=0.5)), 0)

    def test_city_pipeline_multi_ped_and_ghost_peek_spawn(self) -> None:
        source = City3DSource()
        pipeline = SimRiskPipeline()
        self.assertGreaterEqual(len(source.world.pedestrians), 12)
        self.assertGreaterEqual(len(source.world.buildings), 16)

        source.set_controls(throttle=0.7, brake=0.0, steer_dir=0.0)
        ctx = None
        for i in range(15):
            if i == 5:
                spawned = source.spawn_ghost_peek()
                self.assertEqual(spawned.mode, "ghost_peek")
                self.assertTrue(spawned.triggered)
            pkt = source.read()
            self.assertIsNotNone(pkt)
            assert pkt is not None
            self.assertEqual(pkt.frame_bgr.shape, (540, 960, 3))
            ctx = pipeline.step(pkt)

        assert ctx is not None
        self.assertGreater(len(ctx.world_state.pedestrians), 0)
        self.assertGreater(len(ctx.world_state.obstacles), 0)
        self.assertGreater(source.world.ego.y, -24.0)

    def test_city_drive_controller_controls_and_toggles(self) -> None:
        ctrl = CityDriveController()
        # Drive keys
        ctrl.on_key_press("W")
        ctrl.on_key_press("D")
        t, b, s = ctrl.compute_controls()
        self.assertEqual((t, b, s), (1.0, 0.0, 1.0))

        ctrl.on_key_press("Space")
        t2, b2, s2 = ctrl.compute_controls()
        self.assertEqual(b2, 1.0)
        ctrl.clear_keys()
        self.assertEqual(ctrl.compute_controls(), (0.0, 0.0, 0.0))

        # WorldState toggle changes HUD height cleanly (740 <-> 540)
        _, hud_ws = ctrl.step()
        self.assertEqual(hud_ws.shape, (740, 1380, 3))
        ctrl.on_key_press("l")
        ctrl.on_key_press("p")  # pause so timestamp stays frozen while re-rendering toggle
        t_paused = ctrl.source.world.t
        _, hud_no_ws = ctrl.step()
        self.assertEqual(hud_no_ws.shape, (540, 1380, 3))
        self.assertEqual(ctrl.source.world.t, t_paused)

        # Ghost-peek, NoSpeed, NoCalib, Reset, Quit keys
        ped_before = len(ctrl.source.world.pedestrians)
        ctrl.on_key_press("g")
        self.assertEqual(len(ctrl.source.world.pedestrians), ped_before + 1)

        ctrl.on_key_press("v")
        self.assertFalse(ctrl.expose_speed)
        ctrl.on_key_press("k")
        self.assertFalse(ctrl.expose_calib)
        ctrl.on_key_press("r")
        self.assertAlmostEqual(ctrl.source.world.t, 0.0, places=6)
        self.assertEqual(ctrl.on_key_press("Escape"), "quit")


if __name__ == "__main__":
    unittest.main()
