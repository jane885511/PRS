"""End-to-end Stage 1 simulation & Android-ready downstream risk pipeline + metrics collector."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np

from pocs.common.contracts import FrameContext, RawFramePacket, ShadowPolygon, WorldState
from pocs.poc_02_geometry.footprint import polygon_iou
from pocs.poc_02_geometry.ipm import PinholeIPM
from pocs.poc_03_shadow.shadow import (
    compute_blind_shadow,
    compute_degraded_2d_sector,
    evaluate_t3_interval_gate,
    evaluate_t3_single_point,
)
from pocs.poc_04_latent.latent import LatentPedestrianManager
from pocs.poc_04_latent.obstacle_tracker import EnhancedPedestrianTracker, ObstacleTracker
from pocs.poc_05_risk.state_machine import RiskConfig, RiskStateMachine


@dataclass
class MetricsCollector:
    """Collects verification metrics aligned with docs/04_待驗證清單.md."""

    ipm_errors_m: List[float] = field(default_factory=list)
    ipm_rel_errors: List[float] = field(default_factory=list)
    core_10_20m_errors_m: List[float] = field(default_factory=list)
    footprint_ious: List[float] = field(default_factory=list)
    corner_c_errors_m: List[float] = field(default_factory=list)
    corner_c_same_side: List[bool] = field(default_factory=list)
    prior_clamped_count: int = 0

    t1_alert_frames: int = 0
    t1_caution_frames: int = 0
    t1_watch_frames: int = 0
    t2_active_frames: int = 0
    t2_dormant_frames: int = 0
    t2_warning_frames: int = 0
    t3_interval_hits: int = 0
    t3_single_point_hits: int = 0
    degraded_frames: int = 0
    alert_flips: int = 0

    last_ipm_err_m: float = 0.0
    last_fp_iou: float = 0.0
    _prev_was_alert: bool = False
    _seen_latent_ids: set = field(default_factory=set)
    _ped_gt_to_track_ids: Dict[int, List[int]] = field(default_factory=dict)
    _last_latent_pred: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    _was_latent_gt: set = field(default_factory=set)
    exit_point_errors_m: List[float] = field(default_factory=list)
    t_exit_errors_s: List[float] = field(default_factory=list)
    first_warn_ts: Optional[float] = None
    first_corridor_entry_ts: Optional[float] = None

    def record(self, ctx: FrameContext) -> None:
        if ctx.risk is not None:
            is_alert = ctx.risk.global_state == "ALERT"
            if is_alert != self._prev_was_alert and ctx.frame_idx > 0:
                self.alert_flips += 1
            self._prev_was_alert = is_alert

            if ctx.risk.global_state == "ALERT":
                self.t1_alert_frames += 1
                if self.first_warn_ts is None:
                    self.first_warn_ts = ctx.frame_ts
            elif ctx.risk.global_state == "CAUTION_TRACK":
                self.t1_caution_frames += 1
                if self.first_warn_ts is None:
                    self.first_warn_ts = ctx.frame_ts
            elif ctx.risk.global_state == "TRACK_WATCH":
                self.t1_watch_frames += 1
            elif ctx.risk.global_state == "DEGRADED":
                self.degraded_frames += 1

            for r in ctx.risk.object_risks:
                if r.tier == "T2" and r.state == "CAUTION_BLIND" and r.sub_level in ("high", "mid"):
                    self.t2_warning_frames += 1
                    if self.first_warn_ts is None:
                        self.first_warn_ts = ctx.frame_ts
                if r.tier == "T3" and r.state == "CAUTION_BLIND":
                    if self.first_warn_ts is None:
                        self.first_warn_ts = ctx.frame_ts

        for obs in ctx.obstacles:
            if obs.prior_clamped:
                self.prior_clamped_count += 1
            if obs.hypo_level != "none":
                self.t3_interval_hits += 1
            if obs.corner_C_bev is not None and ctx.v_ego is not None:
                sp_lvl = evaluate_t3_single_point(obs.corner_C_bev, ctx.v_ego)
                if sp_lvl != "none":
                    self.t3_single_point_hits += 1

        for lat in ctx.latent:
            self._seen_latent_ids.add(lat.latent_id)
            if lat.status == "ACTIVE":
                self.t2_active_frames += 1
                if lat.exit_point_E is not None and lat.t_exit is not None:
                    self._last_latent_pred[lat.origin_track_id] = {
                        "E": lat.exit_point_E,
                        "t_exit": lat.t_exit,
                        "ts": ctx.frame_ts,
                    }
            else:
                self.t2_dormant_frames += 1

        if ctx.ground_truth is None:
            return

        gt_obs_map = {o["gt_id"]: o for o in ctx.ground_truth.obstacles}
        gt_ped_map = {p["gt_id"]: p for p in ctx.ground_truth.pedestrians}

        for gp in ctx.ground_truth.pedestrians:
            px, py = gp["pos_bev"]
            if abs(px) <= 1.2 and py > 0.0 and self.first_corridor_entry_ts is None:
                self.first_corridor_entry_ts = ctx.frame_ts

        for obs in ctx.obstacles:
            if obs.gt_id is None or obs.gt_id not in gt_obs_map:
                continue
            gt = gt_obs_map[obs.gt_id]
            if obs.footprint_bev is not None:
                iou = polygon_iou(obs.footprint_bev, gt["footprint_bev"])
                self.footprint_ious.append(iou)
                self.last_fp_iou = iou
                y_est = float(np.min(obs.footprint_bev[:, 1]))
                y_gt = float(np.min(gt["footprint_bev"][:, 1]))
                err = abs(y_est - y_gt)
                self.ipm_errors_m.append(err)
                self.ipm_rel_errors.append(err / max(y_gt, 1e-3))
                self.last_ipm_err_m = err
                if 10.0 <= y_gt <= 20.0:
                    self.core_10_20m_errors_m.append(err)
            if obs.corner_C_bev is not None:
                c_gt = gt["corner_C_bev"]
                c_err = math.hypot(obs.corner_C_bev[0] - c_gt[0], obs.corner_C_bev[1] - c_gt[1])
                self.corner_c_errors_m.append(c_err)
                same_side = (obs.corner_C_bev[0] * c_gt[0]) >= 0.0
                self.corner_c_same_side.append(same_side)

        latent_origin_ids = {l.origin_track_id for l in ctx.latent}
        for tr in ctx.tracks:
            if tr.track_id in latent_origin_ids and tr.gt_id is not None:
                self._was_latent_gt.add(tr.gt_id)
            if tr.time_since_update == 0 and tr.status == "ACTIVE" and tr.gt_id is not None:
                ids = self._ped_gt_to_track_ids.setdefault(tr.gt_id, [])
                if not ids or ids[-1] != tr.track_id:
                    ids.append(tr.track_id)

                if tr.pos_bev is not None and tr.gt_id in gt_ped_map:
                    gt_pos = gt_ped_map[tr.gt_id]["pos_bev"]
                    err = abs(tr.pos_bev[1] - gt_pos[1])
                    self.ipm_errors_m.append(err)
                    self.ipm_rel_errors.append(err / max(gt_pos[1], 1e-3))
                    self.last_ipm_err_m = err
                    if 10.0 <= gt_pos[1] <= 20.0:
                        self.core_10_20m_errors_m.append(err)

                # Measure E and t_exit accuracy on first visible re-emergence frame
                if tr.gt_id in self._was_latent_gt and tr.track_id in self._last_latent_pred and tr.gt_id in gt_ped_map:
                    pred = self._last_latent_pred.pop(tr.track_id)
                    gt_pos = gt_ped_map[tr.gt_id]["pos_bev"]
                    dt_re = max(0.0, ctx.frame_ts - pred["ts"])
                    v_e = float(ctx.v_ego) if ctx.v_ego is not None else 0.0
                    e_now = (pred["E"][0], pred["E"][1] - v_e * dt_re)
                    e_err = math.hypot(gt_pos[0] - e_now[0], gt_pos[1] - e_now[1])
                    t_err = abs(pred["t_exit"] - dt_re)
                    self.exit_point_errors_m.append(e_err)
                    self.t_exit_errors_s.append(t_err)

    def summary(self) -> Dict[str, Any]:
        id_switches = sum(max(0, len(set(v)) - 1) for v in self._ped_gt_to_track_ids.values())
        lead_time = None
        if self.first_warn_ts is not None and self.first_corridor_entry_ts is not None:
            lead_time = self.first_corridor_entry_ts - self.first_warn_ts
        return {
            "mean_ipm_err_m": float(np.mean(self.ipm_errors_m)) if self.ipm_errors_m else None,
            "mean_core_10_20m_err_m": float(np.mean(self.core_10_20m_errors_m)) if self.core_10_20m_errors_m else None,
            "max_core_10_20m_err_m": float(np.max(self.core_10_20m_errors_m)) if self.core_10_20m_errors_m else None,
            "mean_ipm_rel_err": float(np.mean(self.ipm_rel_errors)) if self.ipm_rel_errors else None,
            "mean_footprint_iou": float(np.mean(self.footprint_ious)) if self.footprint_ious else None,
            "max_corner_c_err_m": float(np.max(self.corner_c_errors_m)) if self.corner_c_errors_m else None,
            "corner_c_same_side_rate": float(np.mean(self.corner_c_same_side)) if self.corner_c_same_side else None,
            "prior_clamped_count": self.prior_clamped_count,
            "latent_created_count": len(self._seen_latent_ids),
            "t2_active_frames": self.t2_active_frames,
            "t2_dormant_frames": self.t2_dormant_frames,
            "t2_warning_frames": self.t2_warning_frames,
            "t3_interval_hits": self.t3_interval_hits,
            "t3_single_point_hits": self.t3_single_point_hits,
            "t1_alert_frames": self.t1_alert_frames,
            "t1_caution_frames": self.t1_caution_frames,
            "t1_watch_frames": self.t1_watch_frames,
            "degraded_frames": self.degraded_frames,
            "alert_flips": self.alert_flips,
            "id_switches": id_switches,
            "exit_point_err_m": float(np.median(self.exit_point_errors_m)) if self.exit_point_errors_m else None,
            "t_exit_err_s": float(np.median(self.t_exit_errors_s)) if self.t_exit_errors_s else None,
            "warning_lead_s": lead_time,
        }


class SimRiskPipeline:
    """Runs Modules 2 -> 3 -> 4A -> 5 on RawFramePackets from Sim3D or Android/video sources."""

    def __init__(self, risk_config: Optional[RiskConfig] = None, detector: Optional[Any] = None) -> None:
        if risk_config is None:
            cfg_path = Path(__file__).resolve().parents[2] / "configs" / "risk.yaml"
            risk_config = RiskConfig.from_yaml(cfg_path)
        self.cfg = risk_config
        self.detector = detector
        self.obs_tracker = ObstacleTracker(
            static_disp_eps=self.cfg.obstacle_static_disp_eps,
            static_speed_eps=self.cfg.obstacle_static_speed_eps,
            static_frames=self.cfg.obstacle_static_frames,
            corridor_half_total=self.cfg.corridor_half_total,
        )
        self.ped_tracker = EnhancedPedestrianTracker(
            max_lost_frames=int(round(self.cfg.latent_max_occlusion_s * 30.0)),
            kp_conf_thresh=self.cfg.occlusion_kp_conf,
            corridor_half_total=self.cfg.corridor_half_total,
        )
        self.latent_mgr = LatentPedestrianManager(
            overlap_ratio_thresh=self.cfg.occlusion_overlap_ratio,
            kp_conf_thresh=self.cfg.occlusion_kp_conf,
            occlusion_trigger_frames=self.cfg.occlusion_trigger_frames,
            min_obs_frames=self.cfg.latent_min_obs_frames,
            max_occlusion_s=self.cfg.latent_max_occlusion_s,
            high_vel_std=self.cfg.latent_high_vel_std,
            tcorridor_spare=self.cfg.tcorridor_spare,
            corridor_half_total=self.cfg.corridor_half_total,
        )
        self.state_machine = RiskStateMachine(self.cfg)
        self.world_state = WorldState()
        self.metrics = MetricsCollector()

    def reset(self) -> None:
        if self.detector is not None and hasattr(self.detector, "reset"):
            self.detector.reset()
        self.obs_tracker.reset()
        self.ped_tracker.reset()
        self.latent_mgr.reset()
        self.state_machine.reset()
        self.world_state = WorldState()
        self.metrics = MetricsCollector()

    def step(self, packet: RawFramePacket) -> FrameContext:
        t0 = time.perf_counter()
        ipm = PinholeIPM(packet.camera_calib) if packet.camera_calib is not None else None
        det_timings: Dict[str, float] = {}
        if packet.mock_det_pose is not None or packet.mock_det_obj is not None:
            det_pose = packet.mock_det_pose if packet.mock_det_pose is not None else []
            det_obj = packet.mock_det_obj if packet.mock_det_obj is not None else []
        elif self.detector is not None:
            det_pose, det_obj, det_timings = self.detector.detect(packet.frame_bgr, packet.frame_idx)
        else:
            det_pose = []
            det_obj = []
        img_h, img_w = packet.frame_bgr.shape[:2]

        obstacles = self.obs_tracker.update(det_obj, ipm, packet.frame_ts, packet.v_ego)
        tracks = self.ped_tracker.update(det_pose, ipm, packet.frame_ts, packet.v_ego)

        blind_sectors: List[ShadowPolygon] = []
        for obs in obstacles:
            if ipm is None:
                blind_sectors.append(compute_degraded_2d_sector(obs.obstacle_id, obs.bbox_px, img_w, img_h))
                obs.hypo_level = "none"
            else:
                sh = compute_blind_shadow(obs.obstacle_id, obs.footprint_bev)
                if sh is not None:
                    blind_sectors.append(sh)
                    obs.corner_C_bev = sh.corner_C_bev
                    t3 = evaluate_t3_interval_gate(
                        obs.corner_C_bev,
                        packet.v_ego,
                        corridor_half_total=self.cfg.corridor_half_total,
                        vehicle_eff_len=self.cfg.ego_effective_len,
                        v_walk=self.cfg.v_walk,
                        v_mid_min=self.cfg.v_mid_min,
                        v_typ=self.cfg.v_typ,
                        v_mid_max=self.cfg.v_mid_max,
                        v_max=self.cfg.v_max,
                        t_ego_max=self.cfg.hypo_eval_t_ego_max,
                    )
                    obs.hypo_level = str(t3["hypo_level"])
                    obs.v_req = t3["v_req"]  # type: ignore[assignment]
                    obs.v_range = t3["v_range"]  # type: ignore[assignment]
                    obs.d_lateral = t3["d_lateral"]  # type: ignore[assignment]
                    obs.t_ego_hypo = t3["t_ego"]  # type: ignore[assignment]

        latent = (
            self.latent_mgr.update(
                tracks=tracks,
                obstacles=obstacles,
                shadows=blind_sectors,
                frame_ts=packet.frame_ts,
                v_ego=packet.v_ego,
                ped_tracker=self.ped_tracker,
                obs_tracker=self.obs_tracker,
            )
            if ipm is not None
            else []
        )

        ctx = FrameContext(
            frame_idx=packet.frame_idx,
            t_mono=t0,
            frame_ts=packet.frame_ts,
            frame_bgr=packet.frame_bgr,
            v_ego=packet.v_ego,
            camera_calib=packet.camera_calib,
            det_pose=det_pose,
            det_obj=det_obj,
            tracks=tracks,
            obstacles=obstacles,
            latent=latent,
            blind_sectors=blind_sectors,
            ground_truth=packet.ground_truth,
        )
        ctx.risk = self.state_machine.update(ctx)
        self.world_state.sync_from_frame(
            frame_idx=packet.frame_idx,
            frame_ts=packet.frame_ts,
            tracks=tracks,
            obstacles=obstacles,
            latents=latent,
        )
        ctx.world_state = self.world_state.snapshot()
        ctx.timings.update(det_timings)
        ctx.timings["pipeline_ms"] = (time.perf_counter() - t0) * 1000.0
        self.metrics.record(ctx)
        return ctx
