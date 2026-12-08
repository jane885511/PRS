"""Unit tests for Module 5 PoC: Risk state machine, hysteresis, priority, and degraded modes (F2, F5-F8)."""

from __future__ import annotations

import csv
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from pocs.common.contracts import (
    CameraCalibration,
    FrameContext,
    LatentPedestrian,
    ObstacleTrack,
    PedestrianTrackState,
)
from pocs.poc_05_risk.state_machine import RiskConfig, RiskStateMachine, StateLogWriter

RISK_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "risk.yaml"
CAM_CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "camera_sim.yaml"


def _dummy_ped(
    track_id: int = 1,
    x: float = 0.2,
    y: float = 15.0,
    vx: float = 0.0,
    p_cross: float = 0.85,
    bbox: np.ndarray = None,
) -> PedestrianTrackState:
    if bbox is None:
        bbox = np.array([450.0, 260.0, 510.0, 440.0], dtype=np.float64)
    return PedestrianTrackState(
        track_id=track_id,
        bbox_px=bbox,
        kps_px=np.ones((17, 3), dtype=np.float64),
        kps_norm=np.ones((17, 3), dtype=np.float64) * 0.5,
        pos_bev=(x, y),
        vel_bev_ego=(vx, -8.33),
        vel_bev_world=(vx, 0.0),
        vel_std=0.1,
        heading=0.0,
        facing="SIDE_LEFT",
        p_cross=p_cross,
        traj_px=None,
        traj_bev=None,
        ttc=None,
        hits=10,
        age=10,
        time_since_update=0,
        status="ACTIVE",
        obs_frames=10,
    )


def _dummy_obs(
    obs_id: int = 1,
    collision_ttc: float = None,
    in_corridor: bool = False,
    hypo_level: str = "none",
    v_req: float = None,
) -> ObstacleTrack:
    return ObstacleTrack(
        obstacle_id=obs_id,
        cls_name="car",
        bbox_px=np.array([400.0, 260.0, 560.0, 420.0], dtype=np.float64),
        score=0.95,
        is_static=True,
        pos_bev=(0.1, 10.0),
        vel_bev_ego=(0.0, -8.33),
        footprint_bev=np.array([[-0.8, 8.0], [1.0, 8.0], [1.0, 12.5], [-0.8, 12.5]], dtype=np.float64),
        corner_C_bev=(1.5, 12.5),
        collision_ttc=collision_ttc,
        in_corridor=in_corridor,
        hypo_level=hypo_level,
        v_req=v_req,
        d_lateral=0.3 if hypo_level != "none" else None,
        t_ego_hypo=1.5 if hypo_level != "none" else None,
    )


class TestRiskStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RiskConfig.from_yaml(RISK_CFG_PATH)
        self.calib = CameraCalibration.from_yaml(CAM_CFG_PATH)
        self.frame = np.zeros((540, 960, 3), dtype=np.uint8)

    def test_f2_far_high_intent_no_alert(self) -> None:
        sm = RiskStateMachine(self.cfg)
        for i in range(30):
            ped = _dummy_ped(x=0.3, y=50.0, p_cross=0.90)  # TTC = 50/8.33 = 6.0s (> 5s)
            ctx = FrameContext(i, 0.0, i / 30.0, self.frame, 8.33, self.calib, tracks=[ped])
            risk = sm.update(ctx)
            self.assertNotEqual(risk.global_state, "ALERT")
            self.assertNotEqual(risk.global_state, "CAUTION_TRACK")

    def test_f5_corridor_obstacle_alert_without_p_cross(self) -> None:
        sm = RiskStateMachine(self.cfg)
        states = []
        for i in range(10):
            obs = _dummy_obs(obs_id=1, collision_ttc=1.2, in_corridor=True)
            ctx = FrameContext(i, 0.0, i / 30.0, self.frame, 8.33, self.calib, obstacles=[obs])
            risk = sm.update(ctx)
            states.append(risk.global_state)
        self.assertEqual(states[-1], "ALERT")

    def test_f6_intent_mode_never_alert(self) -> None:
        sm = RiskStateMachine(self.cfg)
        # Bbox foot at (480, 460) -> inside normalized corridor ROI [0.36..0.64, 0.58..1.0]
        ped_box = np.array([450.0, 300.0, 510.0, 460.0], dtype=np.float64)
        states = []
        for i in range(10):
            ped = _dummy_ped(x=0.1, y=6.0, p_cross=0.85, bbox=ped_box)
            ctx = FrameContext(i, 0.0, i / 30.0, self.frame, None, self.calib, tracks=[ped])
            risk = sm.update(ctx)
            self.assertEqual(risk.degraded_reason, "no_ego_speed")
            self.assertNotEqual(risk.global_state, "ALERT")
            states.append(risk.global_state)
        self.assertIn("CAUTION_TRACK", states)

    def test_f7_degraded_geometry_mode_no_units(self) -> None:
        sm = RiskStateMachine(self.cfg)
        ped = _dummy_ped()
        obs = _dummy_obs(collision_ttc=1.2, in_corridor=True, hypo_level="high", v_req=1.3)
        ctx = FrameContext(0, 0.0, 0.0, self.frame, 8.33, None, tracks=[ped], obstacles=[obs])
        risk = sm.update(ctx)
        ctx.risk = risk

        self.assertEqual(risk.degraded_reason, "uncalibrated")
        self.assertEqual(risk.global_state, "DEGRADED")
        unit_re = re.compile(r"\d+(?:\.\d+)?\s*(?:m/s|m|s)\b")
        for obj_r in risk.object_risks:
            self.assertIsNone(obj_r.ttc)
            self.assertIsNone(obj_r.d_lateral)
            self.assertIsNone(obj_r.t_ego)
            self.assertIsNone(obj_r.v_req)
            self.assertIsNone(obj_r.t_exit)
            self.assertFalse(unit_re.search(obj_r.badge_text), f"Metric leaked in badge: {obj_r.badge_text}")
            self.assertFalse(unit_re.search(obj_r.reason), f"Metric leaked in reason: {obj_r.reason}")

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "state_log.csv"
            with StateLogWriter(csv_path) as w:
                w.write_frame(ctx)
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                for col in ("ttc", "d_lateral", "t_ego", "v_req", "t_exit"):
                    self.assertEqual(row[col], "")
                self.assertFalse(unit_re.search(row["reason"]))

    def test_f8_hysteresis_and_cooldown_limits_flips(self) -> None:
        sm = RiskStateMachine(self.cfg)
        # Oscillate TTC around 1.5s across 5 seconds (150 frames @ 30fps)
        states = []
        for i in range(150):
            ts = i / 30.0
            # Alternating 1.3s and 2.2s every 0.2s (6 frames)
            ttc_val = 1.3 if (i // 6) % 2 == 0 else 2.2
            obs = _dummy_obs(collision_ttc=ttc_val, in_corridor=True)
            ctx = FrameContext(i, 0.0, ts, self.frame, 8.33, self.calib, obstacles=[obs])
            risk = sm.update(ctx)
            states.append(risk.global_state)

        # Count ALERT <-> non-ALERT transitions across 5s cooldown-limited oscillation
        flips = sum(1 for a, b in zip(states[:-1], states[1:]) if (a == "ALERT") != (b == "ALERT"))
        # 1.0s cooldown + 5-frame exit prevents rapid 0.2s chatter (<= 9 transitions vs ~25 unguarded)
        self.assertLessEqual(flips, 9)
        # Test exact 1.5s boundary oscillation (1.4s <-> 1.7s, staying inside exit_alert_ttc=1.9s) -> 0 exit flips!
        sm.reset()
        boundary_states = []
        for i in range(150):
            ttc_val = 1.4 if (i % 4) < 2 else 1.7
            obs = _dummy_obs(collision_ttc=ttc_val, in_corridor=True)
            ctx = FrameContext(i, 0.0, i / 30.0, self.frame, 8.33, self.calib, obstacles=[obs])
            boundary_states.append(sm.update(ctx).global_state)
        exit_flips = sum(1 for a, b in zip(boundary_states[:-1], boundary_states[1:]) if a == "ALERT" and b != "ALERT")
        self.assertEqual(exit_flips, 0)

    def test_strict_global_priority_order(self) -> None:
        sm = RiskStateMachine(self.cfg)
        ped_caution = _dummy_ped(x=0.1, y=18.0, p_cross=0.80)  # TTC=2.16 -> CAUTION_TRACK after 3 frames
        obs_t3 = _dummy_obs(obs_id=2, hypo_level="high", v_req=1.3, in_corridor=False)
        lat_t2 = LatentPedestrian(
            latent_id=1,
            origin_track_id=9,
            obstacle_id=2,
            created_ts=0.0,
            last_seen_ts=0.0,
            occluded_duration=0.3,
            delta_L0_bev=np.array([0.2, 0.0]),
            L_current_bev=(2.0, 12.0),
            vel_rel_bev=(-1.5, 0.0),
            vel_std=0.1,
            exit_point_E=(1.5, 12.0),
            t_exit=0.5,
            t_exit_range=(0.4, 0.6),
            t_corridor_range=(0.7, 0.9),
            t_ego=0.8,
            t2_level="high",
            status="ACTIVE",
        )

        # T3 beats T1 CAUTION_TRACK
        for i in range(4):
            ctx = FrameContext(i, 0.0, i / 30.0, self.frame, 8.33, self.calib, tracks=[ped_caution], obstacles=[obs_t3])
            risk = sm.update(ctx)
        self.assertEqual(risk.global_tier, "T3")

        # T2 beats T3
        ctx = FrameContext(4, 0.0, 4 / 30.0, self.frame, 8.33, self.calib, tracks=[ped_caution], obstacles=[obs_t3], latent=[lat_t2])
        risk = sm.update(ctx)
        self.assertEqual(risk.global_tier, "T2")

        # T1 ALERT beats T2
        obs_alert = _dummy_obs(obs_id=3, collision_ttc=1.0, in_corridor=True)
        for i in range(5, 8):
            ctx = FrameContext(i, 0.0, i / 30.0, self.frame, 8.33, self.calib, tracks=[ped_caution], obstacles=[obs_t3, obs_alert], latent=[lat_t2])
            risk = sm.update(ctx)
        self.assertEqual(risk.global_state, "ALERT")
        self.assertEqual(risk.global_tier, "T1")


if __name__ == "__main__":
    unittest.main()
