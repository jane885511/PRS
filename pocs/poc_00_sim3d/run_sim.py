"""CLI entry point for interactive 3D simulator, headless benchmark, and Android USB/URL hook."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pocs.common.contracts import CameraCalibration
from pocs.common.frame_source import AndroidPhoneSource, FrameSource, RecordedVideoSource
from pocs.poc_00_sim3d.pipeline_sim import SimRiskPipeline
from pocs.poc_00_sim3d.renderer import render_dual_pane_hud
from pocs.poc_00_sim3d.scenarios import SCENARIO_NAMES, Sim3DSource
from pocs.poc_05_risk.state_machine import StateLogWriter


def _opencv_has_gui() -> bool:
    """Return True if OpenCV was built with an interactive HighGUI window backend."""
    try:
        info = cv2.getBuildInformation()
    except Exception:
        return False
    for line in info.splitlines():
        if re.search(r"\b(Win32 UI|GTK|Cocoa|QT)\b", line, re.IGNORECASE):
            if re.search(r":\s*YES\b", line, re.IGNORECASE):
                return True
    return False


def _safe_cv2_destroy_all_windows() -> None:
    """Destroy OpenCV HighGUI windows only when GUI backend is available."""
    if not _opencv_has_gui():
        return
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


class InteractiveSimController:
    """Shared state and input controller for interactive 3D simulator backends."""

    def __init__(self, initial_scenario: str = "1_ghost_peek_t2") -> None:
        self.scenario_idx = SCENARIO_NAMES.index(initial_scenario) if initial_scenario in SCENARIO_NAMES else 0
        self.src = Sim3DSource(scenario_name=SCENARIO_NAMES[self.scenario_idx])
        self.pipe = SimRiskPipeline()
        self.paused = False
        self.step_once = False
        self.show_world_state = True
        self.last_frame_bgr: Optional[np.ndarray] = None

    def next_frame(self) -> Optional[np.ndarray]:
        """Advance simulation (if running or stepping) and return rendered BGR dual-pane frame."""
        if not self.paused or self.step_once:
            pkt = self.src.read()
            if pkt is None:
                self.src.reset()
                self.pipe.reset()
                pkt = self.src.read()
            if pkt is not None:
                ctx = self.pipe.step(pkt)
                snap = {
                    "last_ipm_err_m": self.pipe.metrics.last_ipm_err_m,
                    "last_fp_iou": self.pipe.metrics.last_fp_iou,
                }
                self.last_frame_bgr = render_dual_pane_hud(
                    ctx,
                    snap,
                    show_world_state=self.show_world_state,
                )
            self.step_once = False
        return self.last_frame_bgr

    @staticmethod
    def map_key_to_action(key_str: str) -> Optional[str]:
        """Map OpenCV ASCII chars or Tkinter keysyms to normalized simulator actions."""
        if not key_str:
            return None
        k = key_str.strip()
        kl = k.lower()
        if kl in ("escape", "x", "\x1b"):
            return "quit"
        if kl in ("space", " "):
            return "toggle_pause"
        if kl in ("period", "."):
            return "step"
        if kl == "r":
            return "reset"
        if kl in ("w", "up"):
            return "speed_up"
        if kl in ("s", "down"):
            return "speed_down"
        if kl == "q":
            return "pitch_up"
        if kl == "e":
            return "pitch_down"
        if kl == "v":
            return "toggle_speed"
        if kl == "k":
            return "toggle_calib"
        if kl == "n":
            return "toggle_noise"
        if kl == "l":
            return "toggle_world_state"
        for digit in ("1", "2", "3", "4", "5", "6", "7"):
            if kl in (digit, f"kp_{digit}"):
                return f"scenario_{digit}"
        return None

    def handle_action(self, action: Optional[str]) -> bool:
        """Apply a simulator action. Return False to quit, True to keep running."""
        if action is None:
            return True
        if action == "quit":
            return False
        if action == "toggle_pause":
            self.paused = not self.paused
            return True
        if action == "step":
            self.paused = True
            self.step_once = True
            return True
        if action == "reset":
            self.src.reset()
            self.pipe.reset()
            if self.paused:
                self.step_once = True
            return True
        if action.startswith("scenario_"):
            idx = int(action.split("_", 1)[1]) - 1
            if 0 <= idx < len(SCENARIO_NAMES):
                self.scenario_idx = idx
                self.src.switch_scenario(SCENARIO_NAMES[idx])
                self.pipe.reset()
                if self.paused:
                    self.step_once = True
            return True
        if action == "speed_up":
            self.src.world.v_ego = (self.src.world.v_ego or 0.0) + (5.0 / 3.6)
        elif action == "speed_down":
            self.src.world.v_ego = max(0.5, (self.src.world.v_ego or 5.0) - (5.0 / 3.6))
        elif action == "pitch_up":
            self.src.world.pitch_delta_rad += math.radians(0.5)
        elif action == "pitch_down":
            self.src.world.pitch_delta_rad -= math.radians(0.5)
        elif action == "toggle_speed":
            self.src.expose_speed = not self.src.expose_speed
        elif action == "toggle_calib":
            self.src.expose_calib = not self.src.expose_calib
        elif action == "toggle_noise":
            self.src.world.pixel_noise_std = 2.0 if self.src.world.pixel_noise_std == 0.0 else 0.0
        elif action == "toggle_world_state":
            self.show_world_state = not self.show_world_state
            self.step_once = True

        if self.paused:
            self.step_once = True
        return True

    def close(self) -> None:
        self.src.close()


def _run_tk_interactive_sim(
    controller: InteractiveSimController,
    auto_close_ms: Optional[int] = None,
) -> None:
    """Run interactive simulator in a Tkinter + Pillow GUI window."""
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("Pedestrian Risk 3D Simulator (Stage 1)")
    root.configure(bg="#181C22")

    btn_style = {"bg": "#2B323D", "fg": "#F0F4F8", "activebackground": "#3B4656", "relief": tk.FLAT, "padx": 6, "pady": 2, "font": ("Consolas", 9)}

    scen_bar = tk.Frame(root, bg="#181C22")
    scen_bar.pack(fill=tk.X, padx=6, pady=(6, 2))
    short_labels = ["1:GhostPeek", "2:CurbBlind", "3:Dormant", "4:CorridorO", "5:FarIntent", "6:CurbOcc", "7:SlopePitch"]
    for idx, label in enumerate(short_labels, start=1):
        tk.Button(
            scen_bar,
            text=label,
            command=lambda i=idx: controller.handle_action(f"scenario_{i}"),
            **btn_style,
        ).pack(side=tk.LEFT, padx=2)

    ctrl_bar = tk.Frame(root, bg="#181C22")
    ctrl_bar.pack(fill=tk.X, padx=6, pady=(2, 4))
    controls = [
        ("Pause/Play [Space]", "toggle_pause"),
        ("Step [.]", "step"),
        ("Reset [R]", "reset"),
        ("Speed+ [W]", "speed_up"),
        ("Speed- [S]", "speed_down"),
        ("Pitch+ [Q]", "pitch_up"),
        ("Pitch- [E]", "pitch_down"),
        ("NoSpeed [V]", "toggle_speed"),
        ("NoCalib [K]", "toggle_calib"),
        ("Noise [N]", "toggle_noise"),
        ("WorldState [L]", "toggle_world_state"),
    ]
    for label, act in controls:
        tk.Button(
            ctrl_bar,
            text=label,
            command=lambda a=act: controller.handle_action(a),
            **btn_style,
        ).pack(side=tk.LEFT, padx=2)

    img_label = tk.Label(root, bg="#181C22", borderwidth=0)
    img_label.pack(padx=6, pady=(0, 6))

    closed = False
    after_id: Optional[str] = None

    def on_close() -> None:
        nonlocal closed, after_id
        if closed:
            return
        closed = True
        if after_id is not None:
            try:
                root.after_cancel(after_id)
            except tk.TclError:
                pass
        try:
            root.destroy()
        except tk.TclError:
            pass

    tk.Button(ctrl_bar, text="Quit [Esc]", command=on_close, bg="#7A2424", fg="#FFFFFF", relief=tk.FLAT, padx=6, pady=2, font=("Consolas", 9)).pack(side=tk.RIGHT, padx=2)

    def on_key(event: Any) -> None:
        key_val = event.keysym or event.char
        action = controller.map_key_to_action(key_val)
        if not controller.handle_action(action):
            on_close()

    def tick() -> None:
        nonlocal after_id
        if closed:
            return
        frame_bgr = controller.next_frame()
        if frame_bgr is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            tk_img = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            img_label.configure(image=tk_img)
            img_label._tk_img = tk_img  # type: ignore[attr-defined]
        delay = 33 if not controller.paused else 50
        after_id = root.after(delay, tick)

    root.bind("<KeyPress>", on_key)
    root.protocol("WM_DELETE_WINDOW", on_close)
    if auto_close_ms is not None:
        root.after(auto_close_ms, on_close)

    try:
        tick()
        root.mainloop()
    finally:
        controller.close()


def _run_tk_external_preview(
    src: FrameSource,
    pipe: SimRiskPipeline,
    source_kind: str,
    max_frames: int,
) -> int:
    """Preview Android USB/RTSP or recorded video in a Tkinter + Pillow window."""
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(f"Android / Video Risk Preview ({source_kind})")
    root.configure(bg="#181C22")
    img_label = tk.Label(root, bg="#181C22", borderwidth=0)
    img_label.pack(padx=6, pady=6)

    frames = 0
    closed = False
    after_id: Optional[str] = None

    def on_close() -> None:
        nonlocal closed, after_id
        if closed:
            return
        closed = True
        if after_id is not None:
            try:
                root.after_cancel(after_id)
            except tk.TclError:
                pass
        try:
            root.destroy()
        except tk.TclError:
            pass

    def on_key(event: Any) -> None:
        if (event.keysym or "").lower() in ("escape", "q", "x"):
            on_close()

    def tick() -> None:
        nonlocal frames, after_id
        if closed:
            return
        if max_frames > 0 and frames >= max_frames:
            on_close()
            return
        pkt = src.read()
        if pkt is None:
            on_close()
            return
        ctx = pipe.step(pkt)
        frames += 1
        frame_bgr = render_dual_pane_hud(ctx, {})
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tk_img = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        img_label.configure(image=tk_img)
        img_label._tk_img = tk_img  # type: ignore[attr-defined]
        after_id = root.after(15, tick)

    root.bind("<KeyPress>", on_key)
    root.protocol("WM_DELETE_WINDOW", on_close)
    tick()
    root.mainloop()
    return frames


def evaluate_scenario_assertions(name: str, summary: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Verify scenario-specific acceptance rules aligned with docs/04."""
    notes: List[str] = []
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        if not cond:
            ok = False
            notes.append(f"FAIL: {msg}")
        else:
            notes.append(f"PASS: {msg}")

    if name == "1_ghost_peek_t2":
        check(summary["latent_created_count"] >= 1, "P->L triggered")
        check(summary["t2_warning_frames"] >= 5, "T2 countdown active")
        check(summary["id_switches"] == 0, "C3 zero ID switches on L->P")
        check(summary["t1_alert_frames"] >= 1, "T1 ALERT after emergence")
        if summary["exit_point_err_m"] is not None:
            check(summary["exit_point_err_m"] < 0.5, f"C5 exit_point_err={summary['exit_point_err_m']:.2f}m < 0.5m")
        if summary["t_exit_err_s"] is not None:
            check(summary["t_exit_err_s"] < 0.5, f"C7 t_exit_err={summary['t_exit_err_s']:.2f}s < 0.5s")
    elif name == "2_curbside_blind_t3":
        check(summary["t3_interval_hits"] >= 10, "D6 interval gate detected tight obstacle")
        check(summary["t3_single_point_hits"] == 0, "D4 single-point baseline missed tight obstacle")
    elif name == "3_dormant_away":
        check(summary["t2_dormant_frames"] >= 5, "C6 L entered DORMANT walking away")
        check(summary["t2_warning_frames"] == 0, "C6 zero T2 warnings when walking away")
    elif name == "4_obstacle_corridor_t1":
        check(summary["t1_alert_frames"] >= 5, "F5 obstacle reached T1 ALERT without p_cross")
    elif name == "5_far_high_intent":
        check(summary["t1_alert_frames"] == 0, "F2 zero red ALERT for far high-intent ped")
        check(summary["t1_watch_frames"] >= 5, "F2 stayed in TRACK_WATCH")
    elif name == "6_curb_occlusion_a3":
        check(summary["prior_clamped_count"] >= 10, "A3 size prior clamped curb-occluded distance")
        if summary["mean_ipm_err_m"] is not None:
            check(summary["mean_ipm_err_m"] < 1.5, f"A3 mean_err={summary['mean_ipm_err_m']:.2f}m < 1.5m")
    elif name == "7_slope_and_pitch_a2_a6":
        if summary["mean_core_10_20m_err_m"] is not None:
            check(summary["mean_core_10_20m_err_m"] < 1.5, f"A6 core_err={summary['mean_core_10_20m_err_m']:.2f}m < 1.5m")
        if summary["mean_ipm_rel_err"] is not None:
            check(summary["mean_ipm_rel_err"] < 0.10, f"A2 rel_err={summary['mean_ipm_rel_err']:.3f} < 0.10")

    return ok, notes


def run_headless_scenarios(
    scenarios: List[str],
    save_screenshots: Optional[Path] = None,
    save_csv_dir: Optional[Path] = None,
    save_report: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run scenarios without GUI and collect quantitative metrics & optional PNGs/CSVs."""
    results: Dict[str, Any] = {}
    all_passed = True

    for name in scenarios:
        src = Sim3DSource(scenario_name=name)
        pipe = SimRiskPipeline()
        writer = StateLogWriter(save_csv_dir / f"{name}_state_log.csv") if save_csv_dir else None

        screenshot_targets = {12, 35, 55, 78, 92} if name == "1_ghost_peek_t2" else {30}
        try:
            while True:
                pkt = src.read()
                if pkt is None:
                    break
                ctx = pipe.step(pkt)
                if writer is not None:
                    writer.write_frame(ctx)
                if save_screenshots is not None and ctx.frame_idx in screenshot_targets:
                    save_screenshots.mkdir(parents=True, exist_ok=True)
                    snap = {
                        "last_ipm_err_m": pipe.metrics.last_ipm_err_m,
                        "last_fp_iou": pipe.metrics.last_fp_iou,
                    }
                    img = render_dual_pane_hud(ctx, snap)
                    cv2.imwrite(str(save_screenshots / f"{name}_f{ctx.frame_idx:03d}.png"), img)
        finally:
            if writer is not None:
                writer.close()
            src.close()

        summary = pipe.metrics.summary()
        passed, notes = evaluate_scenario_assertions(name, summary)
        if not passed:
            all_passed = False
        results[name] = {"passed": passed, "notes": notes, "metrics": summary}

    payload = {"all_passed": all_passed, "scenarios": results}
    if save_report is not None:
        save_report.parent.mkdir(parents=True, exist_ok=True)
        with open(save_report, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return payload


def run_interactive_sim(initial_scenario: str, backend: str = "auto") -> None:
    """Launch interactive dual-pane 3D simulator window (auto-selects Tk when OpenCV HighGUI is unavailable)."""
    controller = InteractiveSimController(initial_scenario=initial_scenario)
    use_tk = backend == "tk" or (backend == "auto" and not _opencv_has_gui())
    if use_tk:
        _run_tk_interactive_sim(controller)
        return

    win_name = "Pedestrian Risk 3D Simulator (Stage 1)"
    try:
        while True:
            frame = controller.next_frame()
            if frame is not None:
                cv2.imshow(win_name, frame)
            code = cv2.waitKey(33 if not controller.paused else 50) & 0xFF
            if code != 255:
                key_str = "\x1b" if code == 27 else chr(code)
                if not controller.handle_action(controller.map_key_to_action(key_str)):
                    break
    finally:
        controller.close()
        _safe_cv2_destroy_all_windows()


def run_external_source_preview(
    source_kind: str,
    camera_id: int,
    stream_url: Optional[str],
    video_path: Optional[str],
    calib_arg: Optional[str],
    udp_port: Optional[int],
    headless: bool,
    max_frames: int,
    gui_backend: str = "auto",
    use_detector: bool = False,
    pose_backend: str = "auto",
) -> None:
    """Preview Android USB/RTSP or recorded video through the same SimRiskPipeline."""
    default_cfg = Path(__file__).resolve().parents[2] / "configs" / "camera_sim.yaml"
    calib = None if (calib_arg and calib_arg.lower() == "none") else CameraCalibration.from_yaml(calib_arg or default_cfg)

    src: FrameSource
    if source_kind == "android-usb":
        src = AndroidPhoneSource(camera_index=camera_id, camera_calib=calib, telemetry_udp_port=udp_port)
    elif source_kind == "android-url":
        if not stream_url:
            raise ValueError("--stream-url is required for android-url source.")
        src = AndroidPhoneSource(stream_url=stream_url, camera_calib=calib, telemetry_udp_port=udp_port)
    else:
        if not video_path:
            raise ValueError("--video is required for video source.")
        src = RecordedVideoSource(video_path=video_path, camera_calib=calib)

    detector = None
    if use_detector:
        from pocs.poc_01_stgcn.pipeline.detector import DetectorConfig, PerceptionDetector

        detector = PerceptionDetector(DetectorConfig(pose_backend=pose_backend))

    pipe = SimRiskPipeline(detector=detector)
    try:
        if not headless and (gui_backend == "tk" or (gui_backend == "auto" and not _opencv_has_gui())):
            frames = _run_tk_external_preview(src, pipe, source_kind, max_frames)
            print(f"Processed {frames} frames from {source_kind}.")
            return

        frames = 0
        pose_ms_samples: List[float] = []
        det_ped_total = 0
        det_obj_total = 0
        while max_frames <= 0 or frames < max_frames:
            pkt = src.read()
            if pkt is None:
                break
            ctx = pipe.step(pkt)
            frames += 1
            if "det_pose_ms" in ctx.timings:
                pose_ms_samples.append(ctx.timings["det_pose_ms"])
            det_ped_total += len(ctx.det_pose)
            det_obj_total += len(ctx.det_obj)
            if not headless:
                img = render_dual_pane_hud(ctx, {})
                cv2.imshow("Android / Video Risk Preview", img)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("x")):
                    break
        if use_detector and pose_ms_samples:
            warm = pose_ms_samples[1:] if len(pose_ms_samples) > 1 else pose_ms_samples
            print(
                f"Processed {frames} frames from {source_kind} "
                f"(ped_dets={det_ped_total}, obj_dets={det_obj_total}, "
                f"pose_ms_mean={float(np.mean(warm)):.2f}ms)."
            )
        else:
            print(f"Processed {frames} frames from {source_kind}.")
    finally:
        src.close()
        if not headless:
            _safe_cv2_destroy_all_windows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Pure-Python 3D Risk Simulator")
    parser.add_argument("--source", choices=["sim", "android-usb", "android-url", "video"], default="sim")
    parser.add_argument("--scenario", default="1_ghost_peek_t2", help="Scenario name or 'all'")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument("--gui", choices=["auto", "tk", "cv2"], default="auto", help="Interactive GUI backend")
    parser.add_argument("--save-report", type=Path, default=None, help="Output JSON report path")
    parser.add_argument("--save-screenshots", type=Path, default=None, help="Output PNG directory")
    parser.add_argument("--save-csv", type=Path, default=None, help="Output state_log.csv directory")
    parser.add_argument("--camera-id", type=int, default=0, help="USB camera index for android-usb")
    parser.add_argument("--stream-url", type=str, default=None, help="RTSP/MJPEG URL for android-url")
    parser.add_argument("--video", type=str, default=None, help="Video file path for video source")
    parser.add_argument("--calib", type=str, default=None, help="Camera YAML path or 'none'")
    parser.add_argument("--udp-port", type=int, default=None, help="Optional UDP port for Android GPS/IMU JSON")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames for external preview")
    parser.add_argument("--use-detector", action="store_true", help="Run Module 1 PerceptionDetector on external sources")
    parser.add_argument(
        "--pose-backend",
        choices=["auto", "cudagraph_fp16", "direct_fp16", "ultralytics"],
        default="auto",
        help="Pose inference backend when --use-detector is set",
    )
    args = parser.parse_args()

    if args.source != "sim":
        run_external_source_preview(
            args.source,
            args.camera_id,
            args.stream_url,
            args.video,
            args.calib,
            args.udp_port,
            args.headless,
            args.max_frames,
            gui_backend=args.gui,
            use_detector=args.use_detector,
            pose_backend=args.pose_backend,
        )
        return 0

    if args.headless:
        targets = SCENARIO_NAMES if args.scenario == "all" else [args.scenario]
        payload = run_headless_scenarios(
            targets,
            save_screenshots=args.save_screenshots,
            save_csv_dir=args.save_csv,
            save_report=args.save_report,
        )
        for name, res in payload["scenarios"].items():
            status = "PASS" if res["passed"] else "FAIL"
            m = res["metrics"]
            print(f"[{status}] {name}")
            print(f"       notes: {', '.join(res['notes'])}")
            print(
                f"       metrics: ipm_err={m['mean_ipm_err_m']} fp_iou={m['mean_footprint_iou']} "
                f"latent={m['latent_created_count']} t2_warn={m['t2_warning_frames']} "
                f"t3_int={m['t3_interval_hits']} t3_sp={m['t3_single_point_hits']} "
                f"alert={m['t1_alert_frames']} id_sw={m['id_switches']}"
            )
        return 0 if payload["all_passed"] else 1

    run_interactive_sim(args.scenario, backend=args.gui)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
