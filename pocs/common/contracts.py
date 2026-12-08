"""Shared data structures matching docs/01_系統架構與模組規格.md."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import yaml


@dataclass
class CameraCalibration:
    """Pinhole camera intrinsics and vehicle-mounted extrinsics."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    pitch_rad: float
    y_cam_offset: float = 0.0

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "CameraCalibration":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if "pitch_rad" in data:
            pitch_rad = float(data["pitch_rad"])
        else:
            pitch_rad = math.radians(float(data.get("pitch_deg", 0.0)))
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            height_m=float(data["height_m"]),
            pitch_rad=pitch_rad,
            y_cam_offset=float(data.get("y_cam_offset", 0.0)),
        )

    def with_pitch_delta(self, delta_rad: float) -> "CameraCalibration":
        return CameraCalibration(
            width=self.width,
            height=self.height,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            height_m=self.height_m,
            pitch_rad=self.pitch_rad + float(delta_rad),
            y_cam_offset=self.y_cam_offset,
        )

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )


@dataclass
class PedDetection:
    """Module 1 pedestrian detection output (pixel + normalized keypoints)."""

    det_id: int
    bbox_px: np.ndarray  # [x1, y1, x2, y2]
    score: float
    kps_px: np.ndarray  # (17, 3) [x_px, y_px, conf]
    kps_norm: np.ndarray  # (17, 3) [x_norm, y_norm, conf]
    is_reliable_size: bool = True
    sim_p_cross: Optional[float] = None
    sim_gt_id: Optional[int] = None


@dataclass
class ObjDetection:
    """Module 1 vehicle / obstacle detection output."""

    det_id: int
    cls_name: str
    bbox_px: np.ndarray  # [x1, y1, x2, y2]
    score: float
    stale: bool = False
    sim_gt_id: Optional[int] = None


@dataclass
class PedestrianTrackState:
    """Module 2 + 3 + 4B tracked visible/coasting/occluded pedestrian P."""

    track_id: int
    bbox_px: np.ndarray
    kps_px: np.ndarray
    kps_norm: np.ndarray
    pos_bev: Optional[Tuple[float, float]]
    vel_bev_ego: Tuple[float, float]
    vel_bev_world: Tuple[float, float]
    vel_std: float
    heading: float
    facing: str
    p_cross: Optional[float]
    traj_px: Optional[np.ndarray]
    traj_bev: Optional[np.ndarray]
    ttc: Optional[float]
    hits: int
    age: int
    time_since_update: int
    status: str  # "ACTIVE" | "COASTING" | "OCCLUDED"
    obs_frames: int
    gt_id: Optional[int] = None
    in_corridor: bool = False
    prior_clamped: bool = False
    score: float = 1.0


@dataclass
class ObstacleTrack:
    """Module 2 + 3 + 4A tracked obstacle O."""

    obstacle_id: int
    cls_name: str
    bbox_px: np.ndarray
    score: float
    is_static: bool
    pos_bev: Optional[Tuple[float, float]]
    vel_bev_ego: Tuple[float, float]
    footprint_bev: Optional[np.ndarray]  # (4, 2) CCW BEV polygon
    corner_C_bev: Optional[Tuple[float, float]]
    has_person: bool = False
    latent_id: Optional[int] = None
    collision_ttc: Optional[float] = None
    hypo_level: str = "none"  # "none" | "low" | "mid" | "high"
    v_req: Optional[float] = None
    v_range: Optional[Tuple[float, float]] = None
    prior_clamped: bool = False
    gt_id: Optional[int] = None
    vel_bev_world: Tuple[float, float] = (0.0, 0.0)
    in_corridor: bool = False
    d_lateral: Optional[float] = None
    t_ego_hypo: Optional[float] = None


@dataclass
class LatentPedestrian:
    """Module 4A latent pedestrian L transitioned from occluded P."""

    latent_id: int
    origin_track_id: int
    obstacle_id: int
    created_ts: float
    last_seen_ts: float
    occluded_duration: float
    delta_L0_bev: np.ndarray  # (2,) offset relative to obstacle reference
    L_current_bev: Tuple[float, float]
    vel_rel_bev: Tuple[float, float]
    vel_std: float
    exit_point_E: Optional[Tuple[float, float]]
    t_exit: Optional[float]
    t_exit_range: Optional[Tuple[float, float]]
    t_corridor_range: Optional[Tuple[float, float]]
    t_ego: Optional[float]
    t2_level: str  # "none" | "low" | "mid" | "high"
    status: str  # "ACTIVE" | "DORMANT"
    L0_now_bev: Optional[Tuple[float, float]] = None
    d_lateral: Optional[float] = None
    downgraded: bool = False


@dataclass
class ShadowPolygon:
    """Module 4A blind-spot shadow sector and lane-side corner C."""

    obstacle_id: int
    shadow_bev: Optional[np.ndarray]  # (M, 2) CCW BEV polygon
    corner_C_bev: Optional[Tuple[float, float]]
    left_ray_end: Optional[Tuple[float, float]]
    right_ray_end: Optional[Tuple[float, float]]
    sector_2d_px: Optional[np.ndarray] = None  # (4, 2) degraded 2D pixel polygon


@dataclass
class ObjectRisk:
    """Per-object risk evaluation output from Module 5."""

    obj_class: str  # "P" | "L" | "O" | "O.hypo"
    obj_id: int
    tier: str  # "T1" | "T2" | "T3" | "DEGRADED"
    state: str  # "CRUISE" | "TRACK_WATCH" | "CAUTION_TRACK" | "CAUTION_BLIND" | "ALERT" | "DEGRADED"
    sub_level: str  # "", "low", "mid", "high", "intent", "uncalibrated"
    p_cross: Optional[float]
    ttc: Optional[float]
    d_lateral: Optional[float]
    t_ego: Optional[float]
    v_req: Optional[float]
    t_exit: Optional[float]
    t_corridor: Optional[float]
    badge_text: str
    voice_cmd: str
    reason: str


@dataclass
class RiskSummary:
    """Module 5 global risk aggregation result."""

    global_state: str
    global_tier: str
    global_sub_level: str
    voice_cmd: str
    degraded_reason: Optional[str]
    object_risks: List[ObjectRisk] = field(default_factory=list)


@dataclass
class SimGroundTruth:
    """Ground-truth snapshot emitted by the 3D simulator for validation."""

    pedestrians: List[Dict[str, Any]]
    obstacles: List[Dict[str, Any]]
    ego_y_world: float
    ego_speed: float
    pitch_true_rad: float
    road_slope: float
    scenario_name: str


@dataclass
class RawFramePacket:
    """Unified input packet produced by any FrameSource."""

    frame_idx: int
    frame_ts: float
    frame_bgr: np.ndarray
    v_ego: Optional[float]
    camera_calib: Optional[CameraCalibration]
    pitch_delta_rad: float = 0.0
    mock_det_pose: Optional[List[PedDetection]] = None
    mock_det_obj: Optional[List[ObjDetection]] = None
    ground_truth: Optional[SimGroundTruth] = None


@dataclass
class WorldStateRow:
    """Single formatted entity row for the live WorldState diagnostic panel."""

    entity_type: str  # "P" | "L" | "O"
    entity_id: int
    status: str
    pos_bev_str: str
    vel_str: str
    relation_str: str
    risk_str: str
    highlight: str  # "red" | "amber" | "amber_dashed" | "white" | "dim"


@dataclass
class WorldState:
    """Persistent cross-frame scene registry holding tracked P, O, and L entities."""

    frame_idx: int = -1
    frame_ts: float = 0.0
    pedestrians: Dict[int, PedestrianTrackState] = field(default_factory=dict)
    obstacles: Dict[int, ObstacleTrack] = field(default_factory=dict)
    latents: Dict[int, LatentPedestrian] = field(default_factory=dict)

    def sync_from_frame(
        self,
        frame_idx: int,
        frame_ts: float,
        tracks: List[PedestrianTrackState],
        obstacles: List[ObstacleTrack],
        latents: List[LatentPedestrian],
    ) -> None:
        self.frame_idx = int(frame_idx)
        self.frame_ts = float(frame_ts)
        self.pedestrians = {t.track_id: t for t in tracks}
        self.obstacles = {o.obstacle_id: o for o in obstacles}
        self.latents = {l.latent_id: l for l in latents}

    def snapshot(self) -> "WorldState":
        return WorldState(
            frame_idx=self.frame_idx,
            frame_ts=self.frame_ts,
            pedestrians=dict(self.pedestrians),
            obstacles=dict(self.obstacles),
            latents=dict(self.latents),
        )

    def build_rows(
        self,
        risk: Optional[RiskSummary],
        calibrated: bool = True,
    ) -> List[WorldStateRow]:
        """Build ordered display rows for P, L, and O entities (respects F7 uncalibrated rule)."""
        risk_map: Dict[Tuple[str, int], ObjectRisk] = {}
        if risk is not None:
            for r in risk.object_risks:
                risk_map[(r.obj_class, r.obj_id)] = r

        latent_by_ped: Dict[int, LatentPedestrian] = {
            lat.origin_track_id: lat for lat in self.latents.values()
        }
        rows: List[WorldStateRow] = []

        # 1. Pedestrians (P)
        for tid in sorted(self.pedestrians.keys()):
            tr = self.pedestrians[tid]
            r_obj = risk_map.get(("P", tid))
            if tr.status == "OCCLUDED" or tr.time_since_update > 0:
                hl = "dim"
            elif r_obj is not None and r_obj.state == "ALERT":
                hl = "red"
            elif r_obj is not None and r_obj.state == "CAUTION_TRACK":
                hl = "amber"
            else:
                hl = "white"

            if not calibrated:
                pos_s = "UNCALIB"
                vel_s = "UNCALIB"
                rel_s = f"p={tr.p_cross:.0%}" if tr.p_cross is not None else f"obs={tr.obs_frames}f"
                risk_s = r_obj.state if r_obj is not None else "DEGRADED"
            else:
                pos_s = f"({tr.pos_bev[0]:+.2f},{tr.pos_bev[1]:.2f})" if tr.pos_bev is not None else "--"
                vel_s = f"({tr.vel_bev_world[0]:+.2f},{tr.vel_bev_world[1]:+.2f})"
                linked_l = latent_by_ped.get(tid)
                if tr.status == "OCCLUDED" and linked_l is not None:
                    rel_s = f"lost={tr.time_since_update}f -> L:{linked_l.latent_id}"
                elif tr.time_since_update > 0:
                    rel_s = f"lost={tr.time_since_update}f"
                elif tr.p_cross is not None:
                    rel_s = f"p={tr.p_cross:.0%} obs={tr.obs_frames}f"
                else:
                    rel_s = f"obs={tr.obs_frames}f"

                if tr.status == "OCCLUDED":
                    risk_s = f"-> T2 (L:{linked_l.latent_id})" if linked_l is not None else "OCCLUDED"
                elif r_obj is not None:
                    if r_obj.ttc is not None:
                        risk_s = f"T1 {r_obj.state} TTC={r_obj.ttc:.1f}s"
                    elif r_obj.sub_level == "intent":
                        risk_s = f"T1 {r_obj.state} (INTENT)"
                    else:
                        risk_s = f"T1 {r_obj.state}"
                else:
                    risk_s = "--"

            rows.append(
                WorldStateRow(
                    entity_type="P",
                    entity_id=tid,
                    status=tr.status,
                    pos_bev_str=pos_s,
                    vel_str=vel_s,
                    relation_str=rel_s,
                    risk_str=risk_s,
                    highlight=hl,
                )
            )

        # 2. Latent Pedestrians (L)
        if calibrated:
            for lid in sorted(self.latents.keys()):
                lat = self.latents[lid]
                hl = "amber_dashed" if lat.status == "ACTIVE" else "dim"
                pos_s = f"({lat.L_current_bev[0]:+.2f},{lat.L_current_bev[1]:.2f})"
                vel_s = f"({lat.vel_rel_bev[0]:+.2f},{lat.vel_rel_bev[1]:+.2f})"
                if lat.status == "ACTIVE" and lat.t_exit is not None:
                    rel_s = f"O:{lat.obstacle_id} E:{lat.t_exit:.1f}s"
                else:
                    rel_s = f"O:{lat.obstacle_id} ({lat.status})"
                if lat.status == "ACTIVE" and lat.t2_level != "none" and lat.t_corridor_range is not None:
                    risk_s = f"T2 {lat.t2_level.upper()} C:{lat.t_corridor_range[0]:.1f}s"
                else:
                    risk_s = f"T2 {lat.status}"

                rows.append(
                    WorldStateRow(
                        entity_type="L",
                        entity_id=lid,
                        status=lat.status,
                        pos_bev_str=pos_s,
                        vel_str=vel_s,
                        relation_str=rel_s,
                        risk_str=risk_s,
                        highlight=hl,
                    )
                )

        # 3. Obstacles (O)
        for oid in sorted(self.obstacles.keys()):
            obs = self.obstacles[oid]
            r_t1 = risk_map.get(("O", oid))
            r_t3 = risk_map.get(("O.hypo", oid))
            if r_t1 is not None and r_t1.state == "ALERT":
                hl = "red"
            elif (r_t1 is not None and r_t1.state == "CAUTION_TRACK") or (r_t3 is not None):
                hl = "amber"
            else:
                hl = "white"
            st_s = "STATIC" if obs.is_static else "DYNAMIC"

            if not calibrated:
                pos_s = "UNCALIB"
                vel_s = "UNCALIB"
                rel_s = f"{obs.cls_name} has_P={obs.has_person}"
                risk_s = "DEGRADED"
            else:
                pos_s = f"({obs.pos_bev[0]:+.2f},{obs.pos_bev[1]:.2f})" if obs.pos_bev is not None else "--"
                vel_s = f"({obs.vel_bev_world[0]:+.2f},{obs.vel_bev_world[1]:+.2f})"
                rel_s = f"{obs.cls_name} has_P={obs.has_person}" + (f" L:{obs.latent_id}" if obs.latent_id is not None else "")
                if r_t1 is not None and r_t1.state in ("ALERT", "CAUTION_TRACK") and obs.collision_ttc is not None:
                    risk_s = f"T1 {r_t1.state} TTC={obs.collision_ttc:.1f}s"
                elif obs.hypo_level != "none":
                    risk_s = f"T3 {obs.hypo_level.upper()} v={obs.v_req:.1f}m/s" if obs.v_req is not None else f"T3 {obs.hypo_level.upper()}"
                else:
                    risk_s = f"T1 {r_t1.state}" if r_t1 is not None else "T1 CRUISE"

            rows.append(
                WorldStateRow(
                    entity_type="O",
                    entity_id=oid,
                    status=st_s,
                    pos_bev_str=pos_s,
                    vel_str=vel_s,
                    relation_str=rel_s,
                    risk_str=risk_s,
                    highlight=hl,
                )
            )
        return rows


@dataclass
class FrameContext:
    """Shared per-frame container matching docs/01 Section 3."""

    frame_idx: int
    t_mono: float
    frame_ts: float
    frame_bgr: np.ndarray
    v_ego: Optional[float]
    camera_calib: Optional[CameraCalibration] = None
    det_pose: List[PedDetection] = field(default_factory=list)
    det_obj: List[ObjDetection] = field(default_factory=list)
    tracks: List[PedestrianTrackState] = field(default_factory=list)
    obstacles: List[ObstacleTrack] = field(default_factory=list)
    latent: List[LatentPedestrian] = field(default_factory=list)
    blind_sectors: List[ShadowPolygon] = field(default_factory=list)
    risk: Optional[RiskSummary] = None
    timings: Dict[str, float] = field(default_factory=dict)
    ground_truth: Optional[SimGroundTruth] = None
    world_state: Optional[WorldState] = None
