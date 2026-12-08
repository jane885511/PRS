"""Unit and pipeline-bridge tests for Module 1 PerceptionDetector."""

from __future__ import annotations

import unittest

import numpy as np

from pocs.common.contracts import CameraCalibration, RawFramePacket
from pocs.poc_00_sim3d.pipeline_sim import SimRiskPipeline
from pocs.poc_01_stgcn.pipeline.detector import (
    DetectorConfig,
    PerceptionDetector,
    apply_ghost_skeleton_gate,
    build_ped_detections,
    compute_letterbox_params,
    is_ego_hood_artifact,
)


def _make_skeleton(x0: float, y0: float, w: float, h: float, conf: float = 0.9) -> np.ndarray:
    kp = np.zeros((17, 3), dtype=np.float32)
    xs = np.linspace(x0, x0 + w, 17, dtype=np.float32)
    ys = np.linspace(y0, y0 + h, 17, dtype=np.float32)
    kp[:, 0] = xs
    kp[:, 1] = ys
    kp[:, 2] = conf
    return kp


class TestDetectorGatesAndBridge(unittest.TestCase):
    def test_ghost_skeleton_gate_filters_degenerate_and_keeps_valid(self) -> None:
        boxes = np.array(
            [
                [100.0, 200.0, 180.0, 420.0],  # valid
                [300.0, 200.0, 380.0, 420.0],  # low mean kp conf
                [500.0, 200.0, 580.0, 420.0],  # collapsed spread_x <= 5
                [700.0, 200.0, 780.0, 420.0],  # collapsed spread_y <= 5
            ],
            dtype=np.float32,
        )
        scores = np.array([0.85, 0.70, 0.75, 0.80], dtype=np.float32)
        kps = np.stack(
            [
                _make_skeleton(110.0, 210.0, 60.0, 190.0, conf=0.85),
                _make_skeleton(310.0, 210.0, 60.0, 190.0, conf=0.20),
                _make_skeleton(510.0, 210.0, 3.0, 190.0, conf=0.90),
                _make_skeleton(710.0, 210.0, 60.0, 4.0, conf=0.90),
            ],
            axis=0,
        )
        fb, fs, fk = apply_ghost_skeleton_gate(boxes, scores, kps)
        self.assertEqual(len(fb), 1)
        self.assertEqual(len(fs), 1)
        self.assertEqual(len(fk), 1)
        self.assertAlmostEqual(float(fb[0, 0]), 100.0)

    def test_ego_hood_artifact_fixes_left_bound_width_bug(self) -> None:
        w, h = 1920, 1080
        # Bottom-center hood box must be filtered
        hood_box = np.array([760.0, 860.0, 1160.0, 1080.0], dtype=np.float32)
        self.assertTrue(is_ego_hood_artifact(hood_box, w, h))

        # Bottom-left box with cx = 360 (0.25*H=270 < 360 < 480=0.25*W):
        # Old demo_dual.py bug (0.25*H) falsely dropped this; fixed 0.25*W must keep it.
        left_curb_car = np.array([260.0, 820.0, 460.0, 1020.0], dtype=np.float32)
        self.assertFalse(is_ego_hood_artifact(left_curb_car, w, h))

    def test_build_ped_detections_normalizes_and_applies_118px_size_gate(self) -> None:
        boxes = np.array(
            [
                [100.0, 200.0, 160.0, 350.0],  # height = 150 >= 118 -> reliable
                [500.0, 300.0, 540.0, 390.0],  # height = 90 < 118 -> unreliable
            ],
            dtype=np.float32,
        )
        scores = np.array([0.90, 0.55], dtype=np.float32)
        kps = np.stack(
            [
                _make_skeleton(110.0, 210.0, 40.0, 130.0, conf=0.8),
                _make_skeleton(505.0, 305.0, 25.0, 80.0, conf=0.7),
            ],
            axis=0,
        )
        dets = build_ped_detections(boxes, scores, kps, img_w=1920, img_h=1080, reliable_height_px=118.0)
        self.assertEqual(len(dets), 2)
        self.assertTrue(dets[0].is_reliable_size)
        self.assertFalse(dets[1].is_reliable_size)
        self.assertTrue(np.all((dets[0].kps_norm[:, :2] >= 0.0) & (dets[0].kps_norm[:, :2] <= 1.0)))
        self.assertAlmostEqual(float(dets[0].kps_norm[0, 0]), 110.0 / 1920.0, places=5)
        self.assertAlmostEqual(float(dets[0].kps_norm[0, 1]), 210.0 / 1080.0, places=5)

    def test_letterbox_params_full_and_hband(self) -> None:
        full = compute_letterbox_params(1920, 1080, y_band=None, target_w=1280)
        self.assertEqual((full["h_in"], full["w_in"], full["pad_top"]), (736, 1280, 8))
        hb = compute_letterbox_params(1920, 1080, y_band=(0.15, 0.85), target_w=1280)
        self.assertEqual((hb["y0"], hb["y1"], hb["h_in"], hb["w_in"]), (162, 918, 512, 1280))

    def test_half_rate_vehicle_cache_and_pipeline_integration(self) -> None:
        pose_calls = 0
        obj_calls = 0

        def mock_pose(_frame: np.ndarray):
            nonlocal pose_calls
            pose_calls += 1
            boxes = np.array([[880.0, 460.0, 960.0, 660.0]], dtype=np.float32)
            scores = np.array([0.88], dtype=np.float32)
            kps = _make_skeleton(890.0, 480.0, 50.0, 160.0, conf=0.85)[None, :, :]
            return boxes, scores, kps

        def mock_obj(_frame: np.ndarray):
            nonlocal obj_calls
            obj_calls += 1
            return [
                (np.array([1100.0, 420.0, 1320.0, 580.0], dtype=np.float32), 0.91, 2),  # car
                (np.array([760.0, 880.0, 1160.0, 1070.0], dtype=np.float32), 0.80, 2),  # ego hood -> filtered
                (np.array([100.0, 100.0, 200.0, 200.0], dtype=np.float32), 0.99, 9),   # traffic light -> ignored
            ]

        det = PerceptionDetector(DetectorConfig(obj_every_n_frames=2), pose_fn=mock_pose, obj_fn=mock_obj)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        p0, o0, t0 = det.detect(frame, frame_idx=0)
        self.assertEqual((pose_calls, obj_calls), (1, 1))
        self.assertEqual(len(p0), 1)
        self.assertEqual(len(o0), 1)
        self.assertEqual(o0[0].cls_name, "car")
        self.assertFalse(o0[0].stale)
        self.assertIn("det_total_ms", t0)

        # Odd frame reuses cached vehicle with stale=True without calling obj_fn
        p1, o1, _ = det.detect(frame, frame_idx=1)
        self.assertEqual((pose_calls, obj_calls), (2, 1))
        self.assertEqual(len(p1), 1)
        self.assertEqual(len(o1), 1)
        self.assertTrue(o1[0].stale)

        # Even frame refreshes vehicle with stale=False
        _, o2, _ = det.detect(frame, frame_idx=2)
        self.assertEqual((pose_calls, obj_calls), (3, 2))
        self.assertFalse(o2[0].stale)

        # SimRiskPipeline integration with detector bridge (no mock_det_* in packet)
        det.reset()
        pipe = SimRiskPipeline(detector=det)
        calib = CameraCalibration(
            width=1920,
            height=1080,
            fx=1100.0,
            fy=1100.0,
            cx=960.0,
            cy=540.0,
            height_m=1.25,
            pitch_rad=0.0,
        )
        ctx = None
        for idx in range(3):
            pkt = RawFramePacket(
                frame_idx=idx,
                frame_ts=idx / 30.0,
                frame_bgr=frame,
                v_ego=8.33,
                camera_calib=calib,
            )
            ctx = pipe.step(pkt)
            self.assertEqual(len(ctx.det_pose), 1)
            self.assertEqual(len(ctx.det_obj), 1)
            self.assertEqual(ctx.det_obj[0].stale, idx % 2 == 1)
        assert ctx is not None
        self.assertEqual(len(ctx.tracks), 1)
        self.assertEqual(len(ctx.obstacles), 1)
        self.assertIn("det_pose_ms", ctx.timings)
        self.assertIn("pipeline_ms", ctx.timings)


if __name__ == "__main__":
    unittest.main()
