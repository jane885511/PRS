"""End-to-end headless verification tests across all 7 Sim3D scenarios."""

from __future__ import annotations

import re
from pathlib import Path
import tempfile
import unittest

import cv2
from PIL import Image

from pocs.poc_00_sim3d.pipeline_sim import SimRiskPipeline
from pocs.poc_00_sim3d.run_sim import (
    InteractiveSimController,
    _opencv_has_gui,
    run_headless_scenarios,
)
from pocs.poc_00_sim3d.scenarios import SCENARIO_NAMES, Sim3DSource


class TestSim3DEndToEnd(unittest.TestCase):
    def test_all_seven_scenarios_pass_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            payload = run_headless_scenarios(
                SCENARIO_NAMES,
                save_screenshots=tmp_dir / "screens",
                save_csv_dir=tmp_dir / "csv",
                save_report=tmp_dir / "report.json",
            )
            self.assertTrue((tmp_dir / "report.json").exists())
            for name in SCENARIO_NAMES:
                res = payload["scenarios"][name]
                self.assertTrue(res["passed"], f"Scenario {name} failed: {res['notes']} | metrics={res['metrics']}")
                self.assertTrue((tmp_dir / "csv" / f"{name}_state_log.csv").exists())

            # Extra check: D8 pre-warning lead time on classic ghost peek >= 0.5s
            m1 = payload["scenarios"]["1_ghost_peek_t2"]["metrics"]
            self.assertIsNotNone(m1["warning_lead_s"])
            self.assertGreaterEqual(m1["warning_lead_s"], 0.8)

    def test_interactive_controller_and_gui_detection(self) -> None:
        self.assertIsInstance(_opencv_has_gui(), bool)
        ctrl = InteractiveSimController("1_ghost_peek_t2")
        try:
            frame = ctrl.next_frame()
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (740, 1380, 3))
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.assertEqual(pil_img.size, (1380, 740))

            # Toggle WorldState bottom panel off/on with 'l'
            self.assertTrue(ctrl.handle_action(ctrl.map_key_to_action("l")))
            frame_compact = ctrl.next_frame()
            self.assertIsNotNone(frame_compact)
            self.assertEqual(frame_compact.shape, (540, 1380, 3))
            self.assertTrue(ctrl.handle_action(ctrl.map_key_to_action("l")))
            frame_restored = ctrl.next_frame()
            self.assertIsNotNone(frame_restored)
            self.assertEqual(frame_restored.shape, (740, 1380, 3))

            self.assertTrue(ctrl.handle_action(ctrl.map_key_to_action("space")))
            self.assertTrue(ctrl.paused)
            self.assertTrue(ctrl.handle_action(ctrl.map_key_to_action("period")))
            self.assertTrue(ctrl.handle_action(ctrl.map_key_to_action("2")))
            self.assertEqual(ctrl.src.scenario_name, "2_curbside_blind_t3")
            frame2 = ctrl.next_frame()
            self.assertIsNotNone(frame2)

            for key in ("w", "s", "q", "e", "v", "k", "n", "r"):
                self.assertTrue(ctrl.handle_action(ctrl.map_key_to_action(key)))
            self.assertFalse(ctrl.handle_action(ctrl.map_key_to_action("Escape")))
        finally:
            ctrl.close()

    def test_world_state_lifecycle_and_uncalibrated_f7(self) -> None:
        src = Sim3DSource("1_ghost_peek_t2")
        pipe = SimRiskPipeline()
        saw_active = False
        saw_occluded_with_latent = False
        saw_reemerged = False
        unit_re = re.compile(r"\d+(?:\.\d+)?\s*(?:m/s|m|s)\b")

        try:
            while True:
                pkt = src.read()
                if pkt is None:
                    break
                ctx = pipe.step(pkt)
                ws = ctx.world_state
                self.assertIsNotNone(ws)
                rows = ws.build_rows(ctx.risk, calibrated=True)
                self.assertGreaterEqual(len(rows), 1)

                # Verify F7 invariant on build_rows(..., calibrated=False)
                uncal_rows = ws.build_rows(ctx.risk, calibrated=False)
                for r in uncal_rows:
                    for field_val in (r.pos_bev_str, r.vel_str, r.relation_str, r.risk_str):
                        self.assertFalse(unit_re.search(field_val), f"Metric leaked in F7 WorldState row: {field_val}")

                if any(p.status == "ACTIVE" for p in ws.pedestrians.values()) and not ws.latents:
                    if not saw_occluded_with_latent:
                        saw_active = True
                    else:
                        saw_reemerged = True
                if (
                    len(ctx.det_pose) == 0
                    and any(p.status == "OCCLUDED" for p in ws.pedestrians.values())
                    and any(l.status == "ACTIVE" for l in ws.latents.values())
                ):
                    saw_occluded_with_latent = True
        finally:
            src.close()

        self.assertTrue(saw_active)
        self.assertTrue(saw_occluded_with_latent)
        self.assertTrue(saw_reemerged)


if __name__ == "__main__":
    unittest.main()
