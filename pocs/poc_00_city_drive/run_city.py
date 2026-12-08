"""Interactive drivable 3D city PoC runner (Tkinter + Pillow GUI & headless autopilot)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Optional, Set, Tuple

import cv2
import numpy as np

from pocs.common.contracts import FrameContext
from pocs.poc_00_city_drive.city_renderer import render_city_hud
from pocs.poc_00_city_drive.city_source import City3DSource
from pocs.poc_00_sim3d.pipeline_sim import SimRiskPipeline

# Clean right-hand lane avenue loop for --autopilot demo
_AUTOPILOT_LOOP: List[Tuple[float, float]] = [
    (1.8, 43.2),
    (43.2, 43.2),
    (43.2, -43.2),
    (1.8, -43.2),
]


class CityDriveController:
    """State controller bridging keyboard/button controls, City3DSource, and SimRiskPipeline."""

    def __init__(
        self,
        autopilot: bool = False,
        show_world_state: bool = True,
        show_minimap: bool = True,
    ) -> None:
        self.source: City3DSource = City3DSource()
        self.pipeline: SimRiskPipeline = SimRiskPipeline()
        self.autopilot: bool = bool(autopilot)
        self.show_world_state: bool = bool(show_world_state)
        self.show_minimap: bool = bool(show_minimap)
        self.paused: bool = False
        self.expose_speed: bool = True
        self.expose_calib: bool = True
        self.pressed_keys: Set[str] = set()
        self._ap_idx: int = 0
        self.last_ctx: Optional[FrameContext] = None
        self.last_hud: Optional[np.ndarray] = None

    def trigger_ghost_peek(self) -> None:
        self.source.spawn_ghost_peek()

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def toggle_world_state(self) -> None:
        self.show_world_state = not self.show_world_state

    def toggle_minimap(self) -> None:
        self.show_minimap = not self.show_minimap

    def toggle_speed(self) -> None:
        self.expose_speed = not self.expose_speed

    def toggle_calib(self) -> None:
        self.expose_calib = not self.expose_calib

    def reset(self) -> None:
        self.source.reset()
        self.pipeline.reset()
        self._ap_idx = 0
        self.paused = False
        self.pressed_keys.clear()
        self.last_ctx = None
        self.last_hud = None

    def on_key_press(self, key: str) -> Optional[str]:
        k = key.lower()
        if k in ("w", "up", "s", "down", "a", "left", "d", "right", "space"):
            self.pressed_keys.add(k)
            return None
        if k == "g":
            self.trigger_ghost_peek()
        elif k == "p":
            self.toggle_pause()
        elif k == "r":
            self.reset()
        elif k == "l":
            self.toggle_world_state()
        elif k == "m":
            self.toggle_minimap()
        elif k == "v":
            self.toggle_speed()
        elif k == "k":
            self.toggle_calib()
        elif k in ("escape", "x", "q"):
            return "quit"
        return None

    def on_key_release(self, key: str) -> None:
        self.pressed_keys.discard(key.lower())

    def clear_keys(self) -> None:
        self.pressed_keys.clear()

    def compute_controls(self) -> Tuple[float, float, float]:
        keys = self.pressed_keys
        manual_active = any(
            k in keys for k in ("w", "up", "s", "down", "a", "left", "d", "right", "space")
        )
        if manual_active or not self.autopilot:
            throttle = 0.0
            if "w" in keys or "up" in keys:
                throttle += 1.0
            if "s" in keys or "down" in keys:
                throttle -= 1.0
            steer_dir = 0.0
            if "a" in keys or "left" in keys:
                steer_dir -= 1.0
            if "d" in keys or "right" in keys:
                steer_dir += 1.0
            brake = 1.0 if "space" in keys else 0.0
            return throttle, brake, steer_dir

        # Autopilot cruise around the downtown avenue loop
        ego = self.source.world.ego
        tx, ty = _AUTOPILOT_LOOP[self._ap_idx]
        dx = tx - ego.x
        dy = ty - ego.y
        if math.hypot(dx, dy) < 4.5:
            self._ap_idx = (self._ap_idx + 1) % len(_AUTOPILOT_LOOP)
            tx, ty = _AUTOPILOT_LOOP[self._ap_idx]
            dx = tx - ego.x
            dy = ty - ego.y

        target_yaw = math.atan2(dx, dy)
        yaw_err = (target_yaw - ego.yaw + math.pi) % (2.0 * math.pi) - math.pi
        steer_dir = float(max(-1.0, min(1.0, yaw_err / 0.45)))

        # Yield or emergency-brake cleanly for ALERT state and close ahead obstacles
        if self.last_ctx is not None and self.last_ctx.risk.global_state == "ALERT":
            return 0.0, 1.0, steer_dir

        for obs in self.source.world.obstacles:
            xe, ye = obs.center_ego(ego.x, ego.y, ego.yaw)
            if abs(xe) < 1.55 and 0.5 < ye < 9.5:
                return 0.0, 0.9, steer_dir

        target_speed = 6.5 if abs(yaw_err) < 0.4 else 3.8
        if self.last_ctx is not None and self.last_ctx.risk.global_tier in ("T2", "T3"):
            target_speed = min(target_speed, 2.4)

        if ego.speed < target_speed - 0.3:
            throttle, brake = 0.75, 0.0
        elif ego.speed > target_speed + 0.6:
            throttle, brake = 0.0, 0.5
        else:
            throttle, brake = 0.25, 0.0
        return throttle, brake, steer_dir

    def _metrics_snapshot(self) -> dict:
        return {
            "ipm_err_m": self.pipeline.metrics.last_ipm_err_m,
            "fp_iou": self.pipeline.metrics.last_fp_iou,
        }

    def step(self) -> Tuple[FrameContext, np.ndarray]:
        self.source.expose_speed = self.expose_speed
        self.source.expose_calib = self.expose_calib
        _, brake, _ = self.compute_controls()

        if self.paused and self.last_ctx is not None:
            hud = render_city_hud(
                self.last_ctx,
                self.source.world,
                metrics_snapshot=self._metrics_snapshot(),
                show_world_state=self.show_world_state,
                show_minimap=self.show_minimap,
                brake_active=False,
                autopilot=self.autopilot,
            )
            self.last_hud = hud
            return self.last_ctx, hud

        throttle, brake, steer_dir = self.compute_controls()
        self.source.set_controls(throttle, brake, steer_dir)
        pkt = self.source.read()
        assert pkt is not None
        ctx = self.pipeline.step(pkt)
        hud = render_city_hud(
            ctx,
            self.source.world,
            metrics_snapshot=self._metrics_snapshot(),
            show_world_state=self.show_world_state,
            show_minimap=self.show_minimap,
            brake_active=brake > 0.2,
            autopilot=self.autopilot,
        )
        self.last_ctx = ctx
        self.last_hud = hud
        return ctx, hud


def _run_tk_city_drive(
    controller: CityDriveController,
    auto_close_ms: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Tkinter + Pillow interactive driving window (works cleanly with headless OpenCV)."""
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("Stage 1 City Drive - Drivable Multi-Pedestrian Risk Simulator")
    root.configure(bg="#14181e")

    toolbar = tk.Frame(root, bg="#1e242e", padx=6, pady=4)
    toolbar.pack(fill=tk.X)

    def bind_btn(label: str, cmd) -> tk.Button:
        def wrapped() -> None:
            cmd()
            root.focus_set()

        b = tk.Button(
            toolbar,
            text=label,
            command=wrapped,
            bg="#2b3444",
            fg="#e6edf3",
            activebackground="#3b485e",
            activeforeground="#ffffff",
            relief=tk.FLAT,
            padx=8,
            pady=3,
            takefocus=0,
        )
        b.pack(side=tk.LEFT, padx=3)
        return b

    stopped = {"flag": False}

    def quit_app() -> None:
        stopped["flag"] = True
        try:
            root.quit()
            root.destroy()
        except tk.TclError:
            pass

    def toggle_auto() -> None:
        controller.autopilot = not controller.autopilot

    bind_btn("Ghost-Peek [G]", controller.trigger_ghost_peek)
    bind_btn("Pause [P]", controller.toggle_pause)
    bind_btn("Reset [R]", controller.reset)
    bind_btn("WorldState [L]", controller.toggle_world_state)
    bind_btn("Minimap [M]", controller.toggle_minimap)
    bind_btn("F6 NoSpeed [V]", controller.toggle_speed)
    bind_btn("F7 NoCalib [K]", controller.toggle_calib)
    bind_btn("Autopilot", toggle_auto)
    bind_btn("Quit [Esc]", quit_app)

    hint = tk.Label(
        toolbar,
        text="Drive: WASD / Arrows  |  Brake: Space",
        bg="#1e242e",
        fg="#8ab4f8",
        padx=10,
    )
    hint.pack(side=tk.RIGHT)

    img_label = tk.Label(root, bg="#14181e")
    img_label.pack()

    def handle_key_press(event) -> None:
        action = controller.on_key_press(event.keysym)
        if action == "quit":
            quit_app()

    def handle_key_release(event) -> None:
        controller.on_key_release(event.keysym)

    root.bind("<KeyPress>", handle_key_press)
    root.bind("<KeyRelease>", handle_key_release)
    root.bind("<FocusOut>", lambda _e: controller.clear_keys())
    root.protocol("WM_DELETE_WINDOW", quit_app)
    root.focus_set()

    def tick() -> None:
        if stopped["flag"]:
            return
        _, hud = controller.step()
        rgb = cv2.cvtColor(hud, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        img_label.configure(image=photo)
        img_label.image = photo  # keep reference alive
        if not stopped["flag"]:
            root.after(33, tick)

    if auto_close_ms is not None:
        root.after(max(40, int(auto_close_ms)), quit_app)

    tick()
    root.mainloop()
    return controller.last_hud


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 3D City Drive & Multi-Pedestrian Simulator")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI window")
    parser.add_argument("--steps", type=int, default=120, help="Number of simulation frames in headless mode")
    parser.add_argument("--autopilot", action="store_true", help="Enable downtown avenue loop autopilot")
    parser.add_argument(
        "--spawn-ghost-at",
        type=int,
        default=-1,
        help="Optional frame index at which to trigger spawn_ghost_peek_ahead()",
    )
    parser.add_argument(
        "--save-screenshots",
        type=str,
        default="",
        help="Optional directory to save sample HUD screenshots in headless mode",
    )
    parser.add_argument("--no-world-state", action="store_true", help="Hide bottom WorldState panel")
    parser.add_argument("--no-minimap", action="store_true", help="Hide top-right city minimap")
    args = parser.parse_args()

    controller = CityDriveController(
        autopilot=args.autopilot,
        show_world_state=not args.no_world_state,
        show_minimap=not args.no_minimap,
    )

    if args.headless:
        shot_dir = Path(args.save_screenshots) if args.save_screenshots else None
        if shot_dir is not None:
            shot_dir.mkdir(parents=True, exist_ok=True)
        level_counts = {}
        for i in range(max(1, args.steps)):
            if args.spawn_ghost_at == i:
                controller.trigger_ghost_peek()
            ctx, hud = controller.step()
            lvl = f"{ctx.risk.global_tier}_{ctx.risk.global_state}"
            level_counts[lvl] = level_counts.get(lvl, 0) + 1
            if shot_dir is not None and (
                i in (0, 15, 35, 65, 95)
                or (ctx.risk.global_tier in ("T2", "T3") and i % 10 == 0)
                or (ctx.risk.global_state == "ALERT" and i % 10 == 0)
            ):
                out_path = shot_dir / f"city_f{i:03d}_{ctx.risk.global_tier}_{ctx.risk.global_state}.png"
                cv2.imwrite(str(out_path), hud)
        ego = controller.source.world.ego
        print(
            f"[city_drive headless] steps={args.steps} ego=({ego.x:.1f},{ego.y:.1f}) "
            f"v={ego.speed:.2f}m/s levels={level_counts}"
        )
        return

    _run_tk_city_drive(controller)


if __name__ == "__main__":
    main()
