"""Unit tests for Module 4A Part 1 PoC: blind-spot shadow rays, corner C, and T3 interval gate (B2, B5, D4, D6)."""

from __future__ import annotations

import unittest

import numpy as np

from pocs.poc_02_geometry.footprint import point_in_polygon
from pocs.poc_03_shadow.shadow import (
    compute_blind_shadow,
    compute_degraded_2d_sector,
    evaluate_t3_interval_gate,
    evaluate_t3_single_point,
)


class TestShadowAndT3(unittest.TestCase):
    def test_b2_blind_shadow_containment(self) -> None:
        # Parked car on right: X in [1.8, 3.65], Y in [12.0, 16.5]
        fp = np.array([[1.8, 12.0], [3.65, 12.0], [3.65, 16.5], [1.8, 16.5]], dtype=np.float64)
        sh = compute_blind_shadow(1, fp, max_range=30.0)
        self.assertIsNotNone(sh)
        self.assertIsNotNone(sh.shadow_bev)
        # Occluded pedestrian behind car at (2.8, 19.0) MUST lie inside shadow polygon
        self.assertTrue(point_in_polygon((2.8, 19.0), sh.shadow_bev))
        # Visible pedestrian in front of car or in ego lane MUST NOT lie inside shadow polygon
        self.assertFalse(point_in_polygon((2.8, 10.0), sh.shadow_bev))
        self.assertFalse(point_in_polygon((0.5, 19.0), sh.shadow_bev))

    def test_b5_lane_side_corner_selection(self) -> None:
        # Right-side obstacle -> corner C on left (lane-facing) edge
        fp_r = np.array([[1.8, 12.0], [3.65, 12.0], [3.65, 16.5], [1.8, 16.5]], dtype=np.float64)
        sh_r = compute_blind_shadow(1, fp_r)
        self.assertIsNotNone(sh_r)
        self.assertAlmostEqual(sh_r.corner_C_bev[0], 1.8, places=4)
        self.assertAlmostEqual(sh_r.corner_C_bev[1], 16.5, places=4)

        # Left-side obstacle -> corner C on right (lane-facing) edge
        fp_l = np.array([[-3.65, 12.0], [-1.8, 12.0], [-1.8, 16.5], [-3.65, 16.5]], dtype=np.float64)
        sh_l = compute_blind_shadow(2, fp_l)
        self.assertIsNotNone(sh_l)
        self.assertAlmostEqual(sh_l.corner_C_bev[0], -1.8, places=4)
        self.assertAlmostEqual(sh_l.corner_C_bev[1], 16.5, places=4)

    def test_t3_interval_gate_table_exact_values(self) -> None:
        # Exact 4 benchmark rows from docs/03 Section 5.3:
        # v_ego = 30 km/h (8.3333 m/s), W_corr = 2.4m (half=1.2m), h_ego = 0.66s (eff_len = 5.5m)
        v_ego = 5.5 / 0.66  # 8.333333... m/s
        cases = [
            # (d_lateral, t_ego, exp_v_req, exp_v_low, exp_v_high, exp_level)
            (2.5, 2.0, 1.25, 0.94, 2.45, "high"),
            (0.3, 2.0, 0.15, 0.11, 1.35, "high"),
            (1.0, 1.8, 0.56, 0.41, 1.89, "high"),
            # Row 4: [2.16, 9.80] intersects [1.0, 2.5] -> formula evaluates "mid"
            (2.5, 0.5, 5.00, 2.16, 9.80, "mid"),
            # Pure "low" edge case where v_low > 2.5 m/s
            (3.0, 0.5, 6.00, 2.59, 10.80, "low"),
        ]
        for d_lat, t_ego, exp_req, exp_lo, exp_hi, exp_lvl in cases:
            corner = (1.2 + d_lat, t_ego * v_ego)
            res = evaluate_t3_interval_gate(corner, v_ego)
            self.assertAlmostEqual(res["v_req"], exp_req, places=2)
            self.assertAlmostEqual(res["v_range"][0], exp_lo, places=2)
            self.assertAlmostEqual(res["v_range"][1], exp_hi, places=2)
            self.assertEqual(res["hypo_level"], exp_lvl)

    def test_d4_d6_tight_curbside_interval_vs_single_point(self) -> None:
        v_ego = 8.3333
        for d_lat in (0.15, 0.30, 0.45):
            corner = (1.2 + d_lat, 1.5 * v_ego)  # t_ego = 1.5s, d_lateral < 0.5m
            res_int = evaluate_t3_interval_gate(corner, v_ego)
            res_sp = evaluate_t3_single_point(corner, v_ego)
            self.assertEqual(res_int["hypo_level"], "high")
            self.assertEqual(res_sp, "none")

    def test_degraded_2d_sector(self) -> None:
        sh = compute_degraded_2d_sector(1, np.array([580.0, 240.0, 740.0, 380.0]), 960, 540)
        self.assertIsNone(sh.shadow_bev)
        self.assertIsNone(sh.corner_C_bev)
        self.assertIsNotNone(sh.sector_2d_px)
        self.assertEqual(sh.sector_2d_px.shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
