"""Three-tier risk state machine (T1/T2/T3), hysteresis, degraded modes, and CSV logger."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from pocs.common.contracts import (
    FrameContext,
    LatentPedestrian,
    ObjectRisk,
    ObstacleTrack,
    PedestrianTrackState,
    RiskSummary,
)
from pocs.poc_02_geometry.footprint import point_in_polygon


@dataclass
class RiskConfig:
    """Configuration parameters aligned with configs/risk.yaml and docs/03 Sec 6."""

    enter_alert_frames: int = 2
    exit_alert_frames: int = 5
    alert_ttc: float = 1.5
    alert_p_cross: float = 0.50
    exit_alert_ttc: float = 1.9

    enter_caution_frames: int = 3
    exit_caution_frames: int = 10
    caution_ttc: float = 3.0
    caution_intent_p_cross: float = 0.70
    caution_intent_ttc: float = 4.0
    exit_caution_ttc: float = 3.4

    watch_ttc: float = 6.0
    exit_watch_frames: int = 15
    realert_cooldown: float = 1.0
    realert_override_ttc: float = 1.0

    corridor_half_width: float = 0.9
    corridor_margin: float = 0.3
    corridor_exit_margin: float = 0.5
    vehicle_length: float = 4.5
    ego_margin: float = 1.0

    obstacle_static_speed_eps: float = 0.2
    obstacle_static_disp_eps: float = 0.3
    obstacle_static_frames: int = 15

    occlusion_overlap_ratio: float = 0.30
    occlusion_kp_conf: float = 0.30
    occlusion_trigger_frames: int = 3

    latent_min_obs_frames: int = 5
    latent_max_occlusion_s: float = 2.5
    latent_red_eligible: bool = False
    latent_high_vel_std: float = 0.5
    tcorridor_spare: float = 0.3

    v_walk: float = 0.8
    v_typ: float = 1.3
    v_mid_min: float = 1.0
    v_mid_max: float = 2.5
    v_max: float = 4.0
    hypo_eval_t_ego_max: float = 2.5

    ego_intent_p_threshold: float = 0.70
    ego_intent_exit_p: float = 0.35
    ego_intent_frames: int = 3
    ego_intent_exit_frames: int = 10
    corridor_roi_norm: List[List[float]] = field(
        default_factory=lambda: [
            [0.36, 1.00],
            [0.45, 0.58],
            [0.55, 0.58],
            [0.64, 1.00],
        ]
    )

    @property
    def corridor_half_total(self) -> float:
        return self.corridor_half_width + self.corridor_margin

    @property
    def corridor_width(self) -> float:
        return 2.0 * self.corridor_half_total

    @property
    def ego_effective_len(self) -> float:
        return self.vehicle_length + self.ego_margin

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "RiskConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        valid_fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid_fields)


def compute_pedestrian_hybrid_ttc(
    track: PedestrianTrackState,
    v_ego: Optional[float],
    corridor_half_total: float = 1.2,
    vehicle_eff_len: float = 5.5,
) -> Tuple[Optional[float], bool]:
    """Dual-layer TTC: near-term ST-GCN trajectory (0..0.53s) + BEV kinematics (0.53..6.0s)."""
    if track.pos_bev is None or v_ego is None or v_ego <= 0.1:
        return None, False

    x, y = float(track.pos_bev[0]), float(track.pos_bev[1])
    if y <= 0.0:
        return None, False

    vx_w, vy_w = float(track.vel_bev_world[0]), float(track.vel_bev_world[1])

    # Layer 1: near-term trajectory in corridor (0..0.53s)
    if track.traj_bev is not None and len(track.traj_bev) > 0:
        in_traj_mask = (np.abs(track.traj_bev[:, 0]) <= corridor_half_total) & (track.traj_bev[:, 1] > 0.0)
        if np.any(in_traj_mask):
            y_min_traj = float(np.min(track.traj_bev[in_traj_mask, 1]))
            dv = max(float(v_ego) - vy_w, 0.1)
            return float(y_min_traj / dv), True

    # Already inside ego corridor
    if abs(x) <= corridor_half_total:
        dv = float(v_ego) - vy_w
        if dv <= 0.1:
            return None, True
        return float(y / dv), True

    # Layer 2: mid/far kinematic extrapolation toward corridor (0..6.0s)
    if x * vx_w < 0.0 and abs(vx_w) > 0.05:
        t_in = (abs(x) - corridor_half_total) / abs(vx_w)
        t_out = (abs(x) + corridor_half_total) / abs(vx_w)
        if t_in <= 6.0:
            y_conflict = y + vy_w * t_in
            if y_conflict > 0.0:
                t_ego = y_conflict / float(v_ego)
                h_ego = vehicle_eff_len / float(v_ego)
                if t_out >= (t_ego - 1.0) and t_in <= (t_ego + h_ego + 1.0):
                    return float(max(0.0, t_ego)), True

    return None, False


@dataclass
class _T1ObjectState:
    state: str = "CRUISE"  # CRUISE | TRACK_WATCH | CAUTION_TRACK | ALERT
    alert_enter_streak: int = 0
    alert_exit_streak: int = 0
    caution_enter_streak: int = 0
    caution_exit_streak: int = 0
    watch_exit_streak: int = 0
    intent_enter_streak: int = 0
    intent_exit_streak: int = 0
    last_alert_exit_ts: float = -1e9
    last_seen_frame: int = 0


_STATE_RANK: Dict[Tuple[str, str], int] = {
    ("ALERT", "T1"): 6,
    ("CAUTION_BLIND", "T2"): 5,
    ("CAUTION_BLIND", "T3"): 4,
    ("CAUTION_TRACK", "T1"): 3,
    ("TRACK_WATCH", "T1"): 2,
    ("CRUISE", "T1"): 1,
    ("DEGRADED", "DEGRADED"): 0,
}

_SUB_RANK: Dict[str, int] = {"high": 3, "mid": 2, "low": 1, "intent": 1, "uncalibrated": 0, "": 0}


class RiskStateMachine:
    """Evaluates per-object T1/T2/T3 risks, hysteresis, degraded modes, and single-voice arbitration."""

    def __init__(self, config: RiskConfig) -> None:
        self.cfg = config
        self._t1_states: Dict[Tuple[str, int], _T1ObjectState] = {}

    def reset(self) -> None:
        self._t1_states.clear()

    def _get_t1_state(self, key: Tuple[str, int], frame_idx: int) -> _T1ObjectState:
        st = self._t1_states.get(key)
        if st is None:
            st = _T1ObjectState(last_seen_frame=frame_idx)
            self._t1_states[key] = st
        else:
            st.last_seen_frame = frame_idx
        return st

    def _prune_stale(self, frame_idx: int) -> None:
        stale = [k for k, v in self._t1_states.items() if (frame_idx - v.last_seen_frame) > 30]
        for k in stale:
            self._t1_states.pop(k, None)

    def _eval_t1_calibrated(
        self,
        key: Tuple[str, int],
        ttc: Optional[float],
        p_cross: Optional[float],
        x_bev: Optional[float],
        in_corridor: bool,
        is_obstacle: bool,
        frame_idx: int,
        frame_ts: float,
    ) -> str:
        st = self._get_t1_state(key, frame_idx)

        outside_exit = (
            x_bev is not None
            and not in_corridor
            and abs(x_bev) > (self.cfg.corridor_half_total + self.cfg.corridor_exit_margin)
        )

        if is_obstacle:
            alert_cond = ttc is not None and in_corridor and ttc <= self.cfg.alert_ttc
            caution_cond = ttc is not None and in_corridor and ttc <= self.cfg.caution_ttc
            stay_alert_cond = ttc is not None and in_corridor and ttc <= self.cfg.exit_alert_ttc
            stay_caution_cond = ttc is not None and in_corridor and ttc <= self.cfg.exit_caution_ttc
            watch_cond = ttc is not None and ttc <= self.cfg.watch_ttc
        else:
            p_ok_alert = p_cross is None or p_cross >= self.cfg.alert_p_cross
            p_ok_high = p_cross is not None and p_cross >= self.cfg.caution_intent_p_cross
            alert_cond = ttc is not None and ttc <= self.cfg.alert_ttc and p_ok_alert
            caution_cond = ttc is not None and (
                ttc <= self.cfg.caution_ttc
                or (p_ok_high and ttc <= self.cfg.caution_intent_ttc)
            )
            stay_alert_cond = ttc is not None and ttc <= self.cfg.exit_alert_ttc and (
                p_cross is None or p_cross >= 0.35
            )
            stay_caution_cond = ttc is not None and ttc <= self.cfg.exit_caution_ttc
            watch_cond = (ttc is not None and ttc <= self.cfg.watch_ttc) or p_ok_high

        st.alert_enter_streak = st.alert_enter_streak + 1 if alert_cond else 0
        st.caution_enter_streak = st.caution_enter_streak + 1 if caution_cond else 0

        cooldown_active = (frame_ts - st.last_alert_exit_ts) < self.cfg.realert_cooldown
        override_cooldown = ttc is not None and ttc <= self.cfg.realert_override_ttc

        if st.state == "ALERT":
            if stay_alert_cond and not outside_exit:
                st.alert_exit_streak = 0
            else:
                st.alert_exit_streak += 1
                if st.alert_exit_streak >= self.cfg.exit_alert_frames or outside_exit:
                    st.state = "CAUTION_TRACK"
                    st.last_alert_exit_ts = frame_ts
                    st.alert_exit_streak = 0
                    st.alert_enter_streak = 0
        else:
            if st.alert_enter_streak >= self.cfg.enter_alert_frames and (not cooldown_active or override_cooldown):
                st.state = "ALERT"
                st.alert_exit_streak = 0
            elif st.state == "CAUTION_TRACK":
                if outside_exit:
                    st.state = "TRACK_WATCH"
                    st.caution_exit_streak = 0
                elif stay_caution_cond or caution_cond:
                    st.caution_exit_streak = 0
                else:
                    st.caution_exit_streak += 1
                    if st.caution_exit_streak >= self.cfg.exit_caution_frames:
                        st.state = "TRACK_WATCH"
                        st.caution_exit_streak = 0
            elif st.state == "TRACK_WATCH":
                if st.caution_enter_streak >= self.cfg.enter_caution_frames:
                    st.state = "CAUTION_TRACK"
                    st.caution_exit_streak = 0
                elif watch_cond:
                    st.watch_exit_streak = 0
                else:
                    st.watch_exit_streak += 1
                    if st.watch_exit_streak >= self.cfg.exit_watch_frames:
                        st.state = "CRUISE"
                        st.watch_exit_streak = 0
            else:  # CRUISE
                if st.caution_enter_streak >= self.cfg.enter_caution_frames:
                    st.state = "CAUTION_TRACK"
                    st.caution_exit_streak = 0
                elif watch_cond:
                    st.state = "TRACK_WATCH"
                    st.watch_exit_streak = 0

        return st.state

    def _eval_intent_mode(
        self,
        ped: PedestrianTrackState,
        roi_poly_px: np.ndarray,
        frame_idx: int,
    ) -> str:
        st = self._get_t1_state(("P", ped.track_id), frame_idx)
        foot_pt = (
            0.5 * (float(ped.bbox_px[0]) + float(ped.bbox_px[2])),
            float(ped.bbox_px[3]),
        )
        in_roi = point_in_polygon(foot_pt, roi_poly_px)
        p = ped.p_cross if ped.p_cross is not None else 0.0

        enter_cond = in_roi and p >= self.cfg.ego_intent_p_threshold
        exit_cond = (not in_roi) or (p < self.cfg.ego_intent_exit_p)

        st.intent_enter_streak = st.intent_enter_streak + 1 if enter_cond else 0
        if st.state == "CAUTION_TRACK":
            if exit_cond:
                st.intent_exit_streak += 1
                if (not in_roi) or st.intent_exit_streak >= self.cfg.ego_intent_exit_frames:
                    st.state = "TRACK_WATCH"
                    st.intent_exit_streak = 0
            else:
                st.intent_exit_streak = 0
        else:
            if st.intent_enter_streak >= self.cfg.ego_intent_frames:
                st.state = "CAUTION_TRACK"
                st.intent_exit_streak = 0
            else:
                st.state = "TRACK_WATCH"
        return st.state

    def update(self, ctx: FrameContext) -> RiskSummary:
        self._prune_stale(ctx.frame_idx)
        img_h, img_w = ctx.frame_bgr.shape[:2]
        object_risks: List[ObjectRisk] = []

        # Case 1: Degraded Geometry Mode (camera_calib is None -> NO m or s numbers anywhere!)
        if ctx.camera_calib is None:
            for tr in ctx.tracks:
                if tr.time_since_update > 0 or tr.status == "OCCLUDED":
                    continue
                object_risks.append(
                    ObjectRisk(
                        obj_class="P",
                        obj_id=tr.track_id,
                        tier="DEGRADED",
                        state="DEGRADED",
                        sub_level="uncalibrated",
                        p_cross=tr.p_cross,
                        ttc=None,
                        d_lateral=None,
                        t_ego=None,
                        v_req=None,
                        t_exit=None,
                        t_corridor=None,
                        badge_text=f"ID:{tr.track_id} | UNCALIBRATED",
                        voice_cmd="",
                        reason="uncalibrated",
                    )
                )
            for obs in ctx.obstacles:
                object_risks.append(
                    ObjectRisk(
                        obj_class="O",
                        obj_id=obs.obstacle_id,
                        tier="DEGRADED",
                        state="DEGRADED",
                        sub_level="uncalibrated",
                        p_cross=None,
                        ttc=None,
                        d_lateral=None,
                        t_ego=None,
                        v_req=None,
                        t_exit=None,
                        t_corridor=None,
                        badge_text=f"{obs.cls_name.upper()} | UNCALIBRATED",
                        voice_cmd="",
                        reason="uncalibrated",
                    )
                )
            return RiskSummary(
                global_state="DEGRADED",
                global_tier="DEGRADED",
                global_sub_level="uncalibrated",
                voice_cmd="",
                degraded_reason="uncalibrated",
                object_risks=object_risks,
            )

        # Case 2: Intent Mode (calibrated, v_ego is None -> yellow ceiling, NO ALERT!)
        if ctx.v_ego is None:
            roi_px = np.array(
                [[pt[0] * img_w, pt[1] * img_h] for pt in self.cfg.corridor_roi_norm],
                dtype=np.float64,
            )
            best_state = "TRACK_WATCH" if any(t.time_since_update == 0 for t in ctx.tracks) else "CRUISE"
            best_voice = ""
            for tr in ctx.tracks:
                if tr.time_since_update > 0 or tr.status == "OCCLUDED":
                    continue
                st_name = self._eval_intent_mode(tr, roi_px, ctx.frame_idx)
                p_val = tr.p_cross if tr.p_cross is not None else 0.0
                voice = "BEEP" if st_name == "CAUTION_TRACK" else ""
                if st_name == "CAUTION_TRACK":
                    best_state = "CAUTION_TRACK"
                    best_voice = "BEEP"
                object_risks.append(
                    ObjectRisk(
                        obj_class="P",
                        obj_id=tr.track_id,
                        tier="T1",
                        state=st_name,
                        sub_level="intent",
                        p_cross=tr.p_cross,
                        ttc=None,
                        d_lateral=None,
                        t_ego=None,
                        v_req=None,
                        t_exit=None,
                        t_corridor=None,
                        badge_text=f"ID:{tr.track_id} | p:{p_val:.0%} | INTENT",
                        voice_cmd=voice,
                        reason="intent_mode",
                    )
                )
            return RiskSummary(
                global_state=best_state,
                global_tier="T1",
                global_sub_level="intent",
                voice_cmd=best_voice,
                degraded_reason="no_ego_speed",
                object_risks=object_risks,
            )

        # Case 3: Full Calibrated Mode (T1 + T2 + T3)
        # 3a. T1 visible pedestrians P
        for tr in ctx.tracks:
            if tr.time_since_update > 0 or tr.status == "OCCLUDED":
                continue
            ttc, in_corr = compute_pedestrian_hybrid_ttc(
                tr,
                ctx.v_ego,
                corridor_half_total=self.cfg.corridor_half_total,
                vehicle_eff_len=self.cfg.ego_effective_len,
            )
            tr.ttc = ttc
            tr.in_corridor = in_corr
            x_bev = tr.pos_bev[0] if tr.pos_bev is not None else None
            st_name = self._eval_t1_calibrated(
                key=("P", tr.track_id),
                ttc=ttc,
                p_cross=tr.p_cross,
                x_bev=x_bev,
                in_corridor=in_corr,
                is_obstacle=False,
                frame_idx=ctx.frame_idx,
                frame_ts=ctx.frame_ts,
            )
            p_str = f"{tr.p_cross:.0%}" if tr.p_cross is not None else "UNK"
            ttc_str = f"{ttc:.1f}s" if ttc is not None else "--"
            voice = "ALERT: BRAKE NOW" if st_name == "ALERT" else ("BEEP" if st_name == "CAUTION_TRACK" else "")
            d_lat = max(0.0, abs(x_bev) - self.cfg.corridor_half_total) if x_bev is not None else None
            object_risks.append(
                ObjectRisk(
                    obj_class="P",
                    obj_id=tr.track_id,
                    tier="T1",
                    state=st_name,
                    sub_level="",
                    p_cross=tr.p_cross,
                    ttc=ttc,
                    d_lateral=d_lat,
                    t_ego=ttc,
                    v_req=None,
                    t_exit=None,
                    t_corridor=None,
                    badge_text=f"ID:{tr.track_id} | p:{p_str} | TTC:{ttc_str}",
                    voice_cmd=voice,
                    reason=f"T1_{st_name}",
                )
            )

        # 3b. T1 obstacle bodies O & T3 O.hypo
        for obs in ctx.obstacles:
            x_bev = obs.pos_bev[0] if obs.pos_bev is not None else None
            st_name = self._eval_t1_calibrated(
                key=("O", obs.obstacle_id),
                ttc=obs.collision_ttc,
                p_cross=None,
                x_bev=x_bev,
                in_corridor=obs.in_corridor,
                is_obstacle=True,
                frame_idx=ctx.frame_idx,
                frame_ts=ctx.frame_ts,
            )
            dist_y = float(np.min(obs.footprint_bev[:, 1])) if obs.footprint_bev is not None else None
            if obs.collision_ttc is not None:
                badge = f"{obs.cls_name.upper()}:{obs.obstacle_id} | TTC:{obs.collision_ttc:.1f}s"
            elif dist_y is not None:
                badge = f"{obs.cls_name.upper()}:{obs.obstacle_id} | {dist_y:.1f}m"
            else:
                badge = f"{obs.cls_name.upper()}:{obs.obstacle_id}"
            voice = "ALERT: BRAKE NOW" if st_name == "ALERT" else ("BEEP" if st_name == "CAUTION_TRACK" else "")
            object_risks.append(
                ObjectRisk(
                    obj_class="O",
                    obj_id=obs.obstacle_id,
                    tier="T1",
                    state=st_name,
                    sub_level="",
                    p_cross=None,
                    ttc=obs.collision_ttc,
                    d_lateral=obs.d_lateral,
                    t_ego=obs.collision_ttc,
                    v_req=None,
                    t_exit=None,
                    t_corridor=None,
                    badge_text=badge,
                    voice_cmd=voice,
                    reason=f"T1_OBS_{st_name}",
                )
            )

            # T3 O.hypo (strictly independent of has_person / L)
            if obs.hypo_level != "none":
                t3_voice = "T3: BLIND SPOT - SLOW DOWN" if obs.hypo_level in ("high", "mid") else ""
                v_req_str = f"{obs.v_req:.1f}m/s" if obs.v_req is not None else "--"
                t3_badge = f"BLIND | v_req {v_req_str}" if obs.hypo_level == "high" else f"BLIND ({obs.hypo_level})"
                object_risks.append(
                    ObjectRisk(
                        obj_class="O.hypo",
                        obj_id=obs.obstacle_id,
                        tier="T3",
                        state="CAUTION_BLIND",
                        sub_level=obs.hypo_level,
                        p_cross=None,
                        ttc=None,
                        d_lateral=obs.d_lateral,
                        t_ego=obs.t_ego_hypo,
                        v_req=obs.v_req,
                        t_exit=None,
                        t_corridor=None,
                        badge_text=t3_badge,
                        voice_cmd=t3_voice,
                        reason=f"T3_{obs.hypo_level}",
                    )
                )

        # 3c. T2 Latent pedestrians L (yellow ceiling unless latent_red_eligible=True)
        for lat in ctx.latent:
            if lat.status != "ACTIVE" or lat.t2_level == "none":
                continue
            tc_val = lat.t_corridor_range[0] if lat.t_corridor_range is not None else None
            t_ex_val = lat.t_exit
            if lat.t2_level == "high":
                t2_voice = "T2-HIGH: PED EXITING - SLOW DOWN"
            elif lat.t2_level == "mid":
                t2_voice = "T2-MID: PED AHEAD - SLOW DOWN"
            else:
                t2_voice = ""
            ex_s = f"{t_ex_val:.1f}s" if t_ex_val is not None else "--"
            tc_s = f"{tc_val:.1f}s" if tc_val is not None else "--"
            object_risks.append(
                ObjectRisk(
                    obj_class="L",
                    obj_id=lat.latent_id,
                    tier="T2",
                    state="CAUTION_BLIND",
                    sub_level=lat.t2_level,
                    p_cross=None,
                    ttc=None,
                    d_lateral=lat.d_lateral,
                    t_ego=lat.t_ego,
                    v_req=None,
                    t_exit=t_ex_val,
                    t_corridor=tc_val,
                    badge_text=f"LATENT | E:{ex_s} | C:{tc_s}",
                    voice_cmd=t2_voice,
                    reason=f"T2_{lat.t2_level}",
                )
            )

        # Global strict priority aggregation:
        # ALERT (T1) > CAUTION_BLIND (T2) > CAUTION_BLIND (T3) > CAUTION_TRACK (T1) > TRACK_WATCH > CRUISE
        if not object_risks:
            return RiskSummary(
                global_state="CRUISE",
                global_tier="T1",
                global_sub_level="",
                voice_cmd="",
                degraded_reason=None,
                object_risks=[],
            )

        best = max(
            object_risks,
            key=lambda r: (
                _STATE_RANK.get((r.state, r.tier), 0),
                _SUB_RANK.get(r.sub_level, 0),
                1 if r.voice_cmd else 0,
            ),
        )
        return RiskSummary(
            global_state=best.state,
            global_tier=best.tier,
            global_sub_level=best.sub_level,
            voice_cmd=best.voice_cmd,
            degraded_reason=None,
            object_risks=object_risks,
        )


class StateLogWriter:
    """Writes per-frame risk records matching docs/02 Step 12 state_log.csv schema."""

    COLUMNS = [
        "frame",
        "obj_class",
        "obj_id",
        "state",
        "tier",
        "p",
        "ttc",
        "d_lateral",
        "t_ego",
        "v_req",
        "t_exit",
        "voice",
        "reason",
    ]

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.COLUMNS)

    @staticmethod
    def _fmt(val: Optional[float]) -> str:
        return "" if val is None else f"{val:.3f}"

    def write_frame(self, ctx: FrameContext) -> None:
        if ctx.risk is None:
            return
        if not ctx.risk.object_risks:
            self._writer.writerow(
                [
                    ctx.frame_idx,
                    "SYSTEM",
                    0,
                    ctx.risk.global_state,
                    ctx.risk.global_tier,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    ctx.risk.voice_cmd,
                    ctx.risk.degraded_reason or "cruise",
                ]
            )
            return
        for r in ctx.risk.object_risks:
            self._writer.writerow(
                [
                    ctx.frame_idx,
                    r.obj_class,
                    r.obj_id,
                    r.state,
                    r.tier,
                    self._fmt(r.p_cross),
                    self._fmt(r.ttc),
                    self._fmt(r.d_lateral),
                    self._fmt(r.t_ego),
                    self._fmt(r.v_req),
                    self._fmt(r.t_exit),
                    ctx.risk.voice_cmd,
                    r.reason,
                ]
            )

    def close(self) -> None:
        if self._file is not None and not self._file.closed:
            self._file.close()

    def __enter__(self) -> "StateLogWriter":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
