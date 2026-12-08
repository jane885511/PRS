"""Unit tests for Module 3 PoC: IPM roundtrip, slope, curb occlusion, priors, and 2.5D footprints (A1-A7)."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from pocs.common.contracts import CameraCalibration
from pocs.poc_02_geometry.footprint import estimate_footprint_bev, polygon_iou
from pocs.poc_02_geometry.ipm import CLASS_SIZE_PRIORS, PinholeIPM

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "camera_sim.yaml"


def _project_box_bbox(ipm: PinholeIPM, x_min: float, x_max: float, y_near: float, y_far: float, h: float) -> np.ndarray:
    corners = np.array(
        [
            [x_min, y_near, 0.0],
            [x_max, y_near, 0.0],
            [x_max, y_far, 0.0],
            [x_min, y_far, 0.0],
            [x_min, y_near, h],
            [x_max, y_near, h],
            [x_max, y_far, h],
            [x_min, y_far, h],
        ],
        dtype=np.float64,
    )
    uv, ok = ipm.project_points_3d_to_pixel(corners)
    assert np.all(ok)
    return np.array(
        [np.min(uv[:, 0]), np.min(uv[:, 1]), np.max(uv[:, 0]), np.max(uv[:, 1])],
        dtype=np.float64,
    )


class TestGeometryIPM(unittest.TestCase):
    def setUp(self) -> None:
        self.calib = CameraCalibration.from_yaml(CFG_PATH)
        self.ipm = PinholeIPM(self.calib)

    def test_a1_exact_roundtrip(self) -> None:
        for x in (-6.0, -2.5, 0.0, 2.5, 6.0):
            for y in (5.0, 10.0, 15.0, 20.0, 30.0):
                uv = self.ipm.project_3d_to_pixel(np.array([x, y, 0.0]))
                self.assertIsNotNone(uv)
                rec = self.ipm.pixel_to_bev(uv[0], uv[1])
                self.assertIsNotNone(rec)
                self.assertLess(abs(rec[0] - x), 1e-6)
                self.assertLess(abs(rec[1] - y), 1e-6)

    def test_a2_road_slope_within_threshold(self) -> None:
        # Gentle 1% slope: raw flat-ground IPM stays < 10% error in 5-12m
        for y in (6.0, 9.0, 12.0):
            uv = self.ipm.project_3d_to_pixel(np.array([1.5, y, y * 0.01]))
            self.assertIsNotNone(uv)
            rec = self.ipm.pixel_to_bev(uv[0], uv[1])
            self.assertIsNotNone(rec)
            self.assertLess(abs(rec[1] - y) / y, 0.10)

        # Steeper 4% uphill slope (<5% in docs/04 A2): size-prior defensive fusion rescues uphill bias (<10%)
        slope = 0.04
        for y in (8.0, 12.0, 16.0, 20.0):
            w, l, h = CLASS_SIZE_PRIORS["car"]
            corners = np.array(
                [
                    [1.5, y, y * slope],
                    [1.5 + w, y, y * slope],
                    [1.5 + w, y + l, (y + l) * slope],
                    [1.5, y + l, (y + l) * slope],
                    [1.5, y, y * slope + h],
                    [1.5 + w, y, y * slope + h],
                    [1.5 + w, y + l, (y + l) * slope + h],
                    [1.5, y + l, (y + l) * slope + h],
                ],
                dtype=np.float64,
            )
            uv_pts, ok = self.ipm.project_points_3d_to_pixel(corners)
            self.assertTrue(np.all(ok))
            bbox = np.array([np.min(uv_pts[:, 0]), np.min(uv_pts[:, 1]), np.max(uv_pts[:, 0]), np.max(uv_pts[:, 1])])
            fused, _ = self.ipm.estimate_bev_with_prior((0.5 * (bbox[0] + bbox[2]), bbox[3]), bbox, "car")
            self.assertIsNotNone(fused)
            rel_err = abs(fused[1] - y) / y
            self.assertLess(rel_err, 0.10, f"At y={y}m 4% slope rel_err={rel_err:.3f}")

    def test_a3_curb_occlusion_defensive_fusion(self) -> None:
        x_min, x_max, y_near, y_far = 1.8, 3.65, 14.0, 18.5
        bbox = _project_box_bbox(self.ipm, x_min, x_max, y_near, y_far, 1.50)
        # Clip bottom 25% of bbox due to curb occlusion
        clipped = bbox.copy()
        clipped[3] = bbox[3] - 0.25 * (bbox[3] - bbox[1])

        contact = (0.5 * (clipped[0] + clipped[2]), clipped[3])
        raw = self.ipm.pixel_to_bev(*contact)
        self.assertIsNotNone(raw)
        self.assertGreater((raw[1] - y_near) / y_near, 0.20)

        fused, clamped = self.ipm.estimate_bev_with_prior(contact, clipped, "car")
        self.assertTrue(clamped)
        self.assertIsNotNone(fused)
        self.assertLess(abs(fused[1] - y_near) / y_near, 0.10)

    def test_a4_size_prior_across_classes_and_offsets(self) -> None:
        for cls_name in ("car", "truck", "bus", "motorcycle", "utility_box"):
            w_m, l_m, h_m = CLASS_SIZE_PRIORS[cls_name]
            for x_c in (-3.0, 0.0, 3.0):
                y_near = 16.0
                bbox = _project_box_bbox(
                    self.ipm, x_c - 0.5 * w_m, x_c + 0.5 * w_m, y_near, y_near + l_m, h_m
                )
                y_prior = self.ipm.size_prior_distance(bbox, cls_name)
                self.assertIsNotNone(y_prior)
                rel_err = abs(y_prior - y_near) / y_near
                self.assertLess(rel_err, 0.15, f"{cls_name} at x={x_c}: rel_err={rel_err:.3f}")

    def test_a6_pitch_sensitivity_curve(self) -> None:
        ipm_plus = PinholeIPM(self.calib.with_pitch_delta(math.radians(1.0)))
        ipm_minus = PinholeIPM(self.calib.with_pitch_delta(math.radians(-1.0)))

        errs_by_dist = {}
        for y in (10.0, 20.0, 30.0):
            uv = self.ipm.project_3d_to_pixel(np.array([0.0, y, 0.0]))
            rec_nom = self.ipm.pixel_to_bev(*uv)
            self.assertLess(abs(rec_nom[1] - y), 1e-6)
            rec_p = ipm_plus.pixel_to_bev(*uv)
            rec_m = ipm_minus.pixel_to_bev(*uv)
            err_p = abs(rec_p[1] - y) if rec_p else 99.0
            err_m = abs(rec_m[1] - y) if rec_m else 99.0
            errs_by_dist[y] = max(err_p, err_m)

        # Nominal error in 10-20m is exact (<1.5m); pitch sensitivity grows monotonically with distance
        self.assertLess(errs_by_dist[10.0], errs_by_dist[20.0])
        self.assertLess(errs_by_dist[20.0], errs_by_dist[30.0])

    def test_a7_footprint_reconstruction_iou(self) -> None:
        rng = np.random.default_rng(7)
        for x_c in (-2.8, 0.0, 2.8):
            w_m, l_m, h_m = CLASS_SIZE_PRIORS["car"]
            y_near = 15.0
            x_min, x_max = x_c - 0.5 * w_m, x_c + 0.5 * w_m
            gt_poly = np.array(
                [[x_min, y_near], [x_max, y_near], [x_max, y_near + l_m], [x_min, y_near + l_m]],
                dtype=np.float64,
            )
            bbox = _project_box_bbox(self.ipm, x_min, x_max, y_near, y_near + l_m, h_m)
            noisy_bbox = bbox + rng.normal(0.0, 2.0, size=4)
            fp, _, _ = estimate_footprint_bev(self.ipm, noisy_bbox, "car")
            self.assertIsNotNone(fp)
            iou = polygon_iou(fp, gt_poly)
            self.assertGreater(iou, 0.65, f"Footprint IoU too low at x={x_c}: {iou:.3f}")


if __name__ == "__main__":
    unittest.main()
