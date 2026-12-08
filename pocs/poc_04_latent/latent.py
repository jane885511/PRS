"""Latent pedestrian L lifecycle, obstacle-relative anchoring, and exit estimation (docs/02 6.2-6.3, docs/03 5.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from pocs.common.contracts import (
    LatentPedestrian,
    ObstacleTrack,
    PedestrianTrackState,
    ShadowPolygon,
)
from pocs.poc_02_geometry.footprint import point_in_polygon, ray_segment_intersection
from pocs.poc_04_latent.obstacle_tracker import EnhancedPedestrianTracker, ObstacleTracker


def _bbox_overlap_ratio(ped_bbox: np.ndarray, obs_bbox: np.ndarray) -> float:
    xa = max(float(ped_bbox[0]), float(obs_bbox[0]))
    ya = max(float(ped_bbox[1]), float(obs_bbox[1]))
    xb = min(float(ped_bbox[2]), float(obs_bbox[2]))
    yb = min(float(ped_bbox[3]), float(obs_bbox[3]))
    iw = max(0.0, xb - xa)
    ih = max(0.0, yb - ya)
    inter = iw * ih
    ped_area = max(1e-6, (float(ped_bbox[2]) - float(ped_bbox[0])) * (float(ped_bbox[3]) - float(ped_bbox[1])))
    return float(inter / ped_area)


def _mean_kp_conf(kps: np.ndarray) -> float:
    if kps is None or len(kps) == 0:
        return 0.0
    return float(np.mean(kps[:, 2]))


def _obs_reference_point(obs: ObstacleTrack) -> Optional[np.ndarray]:
    if obs.corner_C_bev is not None:
        return np.array(obs.corner_C_bev, dtype=np.float64)
    if obs.pos_bev is not None:
        return np.array(obs.pos_bev, dtype=np.float64)
    return None


@dataclass
class _LatentInternal:
    latent_id: int
    origin_track_id: int
    obstacle_id: int
    created_ts: float
    last_seen_ts: float
    delta_L0_bev: np.ndarray
    vel_rel_bev: np.ndarray
    vel_std: float
    status: str = "ACTIVE"  # ACTIVE | DORMANT


class LatentPedestrianManager:
    """Manages P -> L conversion, obstacle-relative anchoring, exit point E, t_exit, and L -> P re-attachment."""

    def __init__(
        self,
        overlap_ratio_thresh: float = 0.30,
        kp_conf_thresh: float = 0.30,
        occlusion_trigger_frames: int = 3,
        min_obs_frames: int = 5,
        max_occlusion_s: float = 2.5,
        high_vel_std: float = 0.50,
        tcorridor_spare: float = 0.30,
        corridor_half_total: float = 1.2,
    ) -> None:
        self.overlap_ratio_thresh = overlap_ratio_thresh
        self.kp_conf_thresh = kp_conf_thresh
        self.occlusion_trigger_frames = occlusion_trigger_frames
        self.min_obs_frames = min_obs_frames
        self.max_occlusion_s = max_occlusion_s
        self.high_vel_std = high_vel_std
        self.tcorridor_spare = tcorridor_spare
        self.corridor_half_total = corridor_half_total

        self._occ_streaks: Dict[int, Tuple[int, int]] = {}  # track_id -> (obstacle_id, count)
        self._latents: List[_LatentInternal] = []
        self._next_latent_id = 1

    def reset(self) -> None:
        self._occ_streaks.clear()
        self._latents.clear()
        self._next_latent_id = 1

    def _find_occluding_obstacle(
        self,
        ped: PedestrianTrackState,
        obstacles: List[ObstacleTrack],
        shadow_map: Dict[int, ShadowPolygon],
    ) -> Optional[ObstacleTrack]:
        best_obs: Optional[ObstacleTrack] = None
        best_score = -1.0
        kp_conf = _mean_kp_conf(ped.kps_px)
        low_kp = kp_conf < self.kp_conf_thresh

        for obs in obstacles:
            cond1_overlap = _bbox_overlap_ratio(ped.bbox_px, obs.bbox_px) >= self.overlap_ratio_thresh
            cond3_footprint = False
            cond_shadow = False
            if ped.pos_bev is not None:
                if obs.footprint_bev is not None and point_in_polygon(ped.pos_bev, obs.footprint_bev):
                    cond3_footprint = True
                sh = shadow_map.get(obs.obstacle_id)
                if sh is not None and sh.shadow_bev is not None and point_in_polygon(ped.pos_bev, sh.shadow_bev):
                    cond_shadow = True

            # Trigger if any geometric/appearance occlusion condition holds
            cond2_kp = low_kp and (cond1_overlap or cond3_footprint or cond_shadow or _bbox_overlap_ratio(ped.bbox_px, obs.bbox_px) >= 0.05)
            # Also handle COASTING ped that just stepped behind obs shadow or overlaps obs bbox
            if cond1_overlap or cond3_footprint or cond_shadow or cond2_kp:
                dist = 0.0
                if ped.pos_bev is not None and obs.pos_bev is not None:
                    dist = float(np.hypot(ped.pos_bev[0] - obs.pos_bev[0], ped.pos_bev[1] - obs.pos_bev[1]))
                score = 100.0 - dist + (10.0 if cond_shadow or cond3_footprint else 0.0)
                if score > best_score:
                    best_score = score
                    best_obs = obs
        return best_obs

    def _compute_lane_exit(
        self,
        L0_now: np.ndarray,
        vel_rel: np.ndarray,
        obs: ObstacleTrack,
        shadow: Optional[ShadowPolygon],
    ) -> Optional[np.ndarray]:
        """Intersect L(t) ray with obstacle lane-side edge and blind-spot grazing ray."""
        if obs.footprint_bev is None or obs.pos_bev is None:
            return None
        v_mag = float(np.linalg.norm(vel_rel))
        if v_mag < 1e-4:
            return None
        ray_dir = vel_rel / v_mag

        # Candidate boundary segments on the lane-facing boundary of obstacle & shadow
        verts = obs.footprint_bev
        x_min = float(np.min(verts[:, 0]))
        x_max = float(np.max(verts[:, 0]))
        y_near = float(np.min(verts[:, 1]))
        y_far = float(np.max(verts[:, 1]))

        segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        if obs.pos_bev[0] >= 0.0:
            # Right-side obstacle -> lane-side edge at x_min and left shadow tangent ray
            segments.append(((x_min, y_near), (x_min, y_far)))
            if shadow is not None and shadow.corner_C_bev is not None and shadow.left_ray_end is not None:
                segments.append((shadow.corner_C_bev, shadow.left_ray_end))
        else:
            # Left-side obstacle -> lane-side edge at x_max and right shadow tangent ray
            segments.append(((x_max, y_near), (x_max, y_far)))
            if shadow is not None and shadow.corner_C_bev is not None and shadow.right_ray_end is not None:
                segments.append((shadow.corner_C_bev, shadow.right_ray_end))

        best_s = float("inf")
        best_pt: Optional[np.ndarray] = None
        for seg_a, seg_b in segments:
            hit = ray_segment_intersection(L0_now, ray_dir, seg_a, seg_b)
            if hit is not None:
                s_dist, pt = hit
                if s_dist < best_s:
                    best_s = s_dist
                    best_pt = pt
        return best_pt

    def update(
        self,
        tracks: List[PedestrianTrackState],
        obstacles: List[ObstacleTrack],
        shadows: List[ShadowPolygon],
        frame_ts: float,
        v_ego: Optional[float],
        ped_tracker: Optional[EnhancedPedestrianTracker] = None,
        obs_tracker: Optional[ObstacleTracker] = None,
    ) -> List[LatentPedestrian]:
        obs_map: Dict[int, ObstacleTrack] = {o.obstacle_id: o for o in obstacles}
        shadow_map: Dict[int, ShadowPolygon] = {s.obstacle_id: s for s in shadows}
        track_map: Dict[int, PedestrianTrackState] = {t.track_id: t for t in tracks}

        # 1. Re-association (L -> P) and timeout check (C3, C4)
        surviving: List[_LatentInternal] = []
        for lat in self._latents:
            obs = obs_map.get(lat.obstacle_id)
            occluded_duration = frame_ts - lat.last_seen_ts

            # Timeout death (> 2.5s) or obstacle vanished
            if obs is None or occluded_duration > self.max_occlusion_s:
                if obs is not None:
                    obs.has_person = False
                    obs.latent_id = None
                    if obs_tracker is not None:
                        obs_tracker.set_latent_binding(obs.obstacle_id, False, None)
                if ped_tracker is not None and lat.origin_track_id in [t.track_id for t in ped_tracker.tracks]:
                    ped_tracker.set_track_status(lat.origin_track_id, "COASTING")
                continue

            obs_ref = _obs_reference_point(obs)
            if obs_ref is None:
                surviving.append(lat)
                continue

            elapsed = max(0.0, frame_ts - lat.created_ts)
            L0_now = obs_ref + lat.delta_L0_bev
            L_now = L0_now + lat.vel_rel_bev * elapsed

            # Check if original track regained real observation and is clear of occlusion
            reassociated = False
            orig_tr = track_map.get(lat.origin_track_id)
            if orig_tr is not None and orig_tr.time_since_update == 0:
                if self._find_occluding_obstacle(orig_tr, [obs], shadow_map) is None and _mean_kp_conf(orig_tr.kps_px) >= self.kp_conf_thresh:
                    reassociated = True
                    orig_tr.status = "ACTIVE"
                    if ped_tracker is not None:
                        ped_tracker.set_track_status(orig_tr.track_id, "ACTIVE")

            # Check if a new active track appeared near extrapolated L_now (within max(1.5*sigma, 1.2m))
            if not reassociated:
                sigma_pos = max(0.30, lat.vel_std * max(elapsed, 0.2))
                gate_r = max(1.5 * sigma_pos, 1.2)
                active_latent_origins = {x.origin_track_id for x in self._latents}
                for cand in tracks:
                    if cand.time_since_update != 0 or cand.track_id in active_latent_origins:
                        continue
                    if cand.pos_bev is None or _mean_kp_conf(cand.kps_px) < self.kp_conf_thresh:
                        continue
                    if self._find_occluding_obstacle(cand, [obs], shadow_map) is not None:
                        continue
                    dist = float(np.hypot(cand.pos_bev[0] - L_now[0], cand.pos_bev[1] - L_now[1]))
                    if dist <= gate_r:
                        reassociated = True
                        if ped_tracker is not None:
                            ped_tracker.reattach_track_id(cand.track_id, lat.origin_track_id)
                        cand.track_id = lat.origin_track_id
                        cand.status = "ACTIVE"
                        break

            if reassociated:
                obs.has_person = False
                obs.latent_id = None
                if obs_tracker is not None:
                    obs_tracker.set_latent_binding(obs.obstacle_id, False, None)
                continue

            surviving.append(lat)

        self._latents = surviving

        # 2. Occlusion check for P -> L conversion (docs/02 6.2.1 - 6.2.3)
        active_origin_ids = {l.origin_track_id for l in self._latents}
        for ped in tracks:
            if ped.track_id in active_origin_ids:
                ped.status = "OCCLUDED"
                continue
            if ped.pos_bev is None:
                self._occ_streaks.pop(ped.track_id, None)
                continue

            occ_obs = self._find_occluding_obstacle(ped, obstacles, shadow_map)
            if occ_obs is None:
                self._occ_streaks.pop(ped.track_id, None)
                continue

            prev_obs_id, streak = self._occ_streaks.get(ped.track_id, (occ_obs.obstacle_id, 0))
            if prev_obs_id == occ_obs.obstacle_id:
                streak += 1
            else:
                streak = 1
            self._occ_streaks[ped.track_id] = (occ_obs.obstacle_id, streak)

            if streak >= self.occlusion_trigger_frames and ped.obs_frames >= self.min_obs_frames:
                obs_ref = _obs_reference_point(occ_obs)
                if obs_ref is None:
                    continue
                delta_L0 = np.array(ped.pos_bev, dtype=np.float64) - obs_ref
                vel_rel = np.array(ped.vel_bev_world, dtype=np.float64) - np.array(occ_obs.vel_bev_world, dtype=np.float64)

                # Extrapolation direction gate (docs/02 6.2.3 & docs/04 C6)
                n_road_x = -1.0 if obs_ref[0] >= 0.0 else 1.0
                v_dot_n = float(vel_rel[0]) * n_road_x
                v_mag = float(np.linalg.norm(vel_rel))
                status = "DORMANT" if (v_dot_n <= 0.0 or v_mag < 0.15) else "ACTIVE"

                lat_id = self._next_latent_id
                self._next_latent_id += 1
                last_seen = frame_ts - (ped.time_since_update / 30.0)
                lat = _LatentInternal(
                    latent_id=lat_id,
                    origin_track_id=ped.track_id,
                    obstacle_id=occ_obs.obstacle_id,
                    created_ts=frame_ts,
                    last_seen_ts=last_seen,
                    delta_L0_bev=delta_L0,
                    vel_rel_bev=vel_rel,
                    vel_std=max(0.05, float(ped.vel_std)),
                    status=status,
                )
                self._latents.append(lat)
                self._occ_streaks.pop(ped.track_id, None)
                ped.status = "OCCLUDED"
                if ped_tracker is not None:
                    ped_tracker.set_track_status(ped.track_id, "OCCLUDED")
                occ_obs.has_person = True
                occ_obs.latent_id = lat_id
                if obs_tracker is not None:
                    obs_tracker.set_latent_binding(occ_obs.obstacle_id, True, lat_id)

        # 3. Compute per-frame exit point E, t_exit, t_corridor, and T2 sub-level (docs/02 6.3, docs/03 5.2)
        outputs: List[LatentPedestrian] = []
        for lat in self._latents:
            obs = obs_map.get(lat.obstacle_id)
            if obs is None:
                continue
            obs.has_person = True
            obs.latent_id = lat.latent_id
            obs_ref = _obs_reference_point(obs)
            if obs_ref is None:
                continue

            elapsed = max(0.0, frame_ts - lat.created_ts)
            occluded_duration = max(0.0, frame_ts - lat.last_seen_ts)
            L0_now = obs_ref + lat.delta_L0_bev
            L_now = L0_now + lat.vel_rel_bev * elapsed
            v_mag = float(np.linalg.norm(lat.vel_rel_bev))

            exit_pt: Optional[np.ndarray] = None
            status = lat.status
            if status == "ACTIVE":
                exit_pt = self._compute_lane_exit(L0_now, lat.vel_rel_bev, obs, shadow_map.get(obs.obstacle_id))
                if exit_pt is None:
                    status = "DORMANT"
                    lat.status = "DORMANT"

            t_exit: Optional[float] = None
            t_exit_range: Optional[Tuple[float, float]] = None
            t_corr_range: Optional[Tuple[float, float]] = None
            t_ego: Optional[float] = None
            t2_level = "none"
            d_lateral: Optional[float] = None
            downgraded = False

            if status == "ACTIVE" and exit_pt is not None and v_mag >= 0.15:
                dist_total = float(np.linalg.norm(exit_pt - L0_now))
                t_exit = max(0.0, dist_total / v_mag - elapsed)
                d_lateral = max(0.0, abs(float(exit_pt[0])) - self.corridor_half_total)
                vx_abs = abs(float(lat.vel_rel_bev[0]))

                if lat.vel_std > self.high_vel_std:
                    downgraded = True
                    t_exit_range = (t_exit, t_exit)
                    t_c = t_exit + d_lateral / max(vx_abs, 0.1)
                    t_corr_range = (t_c, t_c)
                else:
                    v_lo = max(0.30, v_mag - 3.0 * lat.vel_std)
                    v_hi = v_mag + 3.0 * lat.vel_std
                    t_ex_min = max(0.0, dist_total / v_hi - elapsed)
                    t_ex_max = max(0.0, dist_total / v_lo - elapsed)
                    t_exit_range = (t_ex_min, t_ex_max)

                    vx_lo = max(0.10, vx_abs * (v_lo / v_mag))
                    vx_hi = max(0.10, vx_abs * (v_hi / v_mag))
                    t_c_min = t_ex_min + d_lateral / vx_hi
                    t_c_max = t_ex_max + d_lateral / vx_lo
                    t_corr_range = (t_c_min, t_c_max)

                if v_ego is not None and v_ego > 0.1 and float(exit_pt[1]) > 0.0:
                    t_ego = float(exit_pt[1]) / float(v_ego)
                    tc_min, tc_max = t_corr_range
                    if tc_min <= t_ego <= tc_max:
                        t2_level = "high"
                    elif t_ego > tc_max or (tc_min - t_ego) < self.tcorridor_spare:
                        t2_level = "mid"
                    else:
                        t2_level = "low"

                    if downgraded:
                        if t2_level == "high":
                            t2_level = "mid"
                        elif t2_level == "mid":
                            t2_level = "low"

            outputs.append(
                LatentPedestrian(
                    latent_id=lat.latent_id,
                    origin_track_id=lat.origin_track_id,
                    obstacle_id=lat.obstacle_id,
                    created_ts=lat.created_ts,
                    last_seen_ts=lat.last_seen_ts,
                    occluded_duration=occluded_duration,
                    delta_L0_bev=lat.delta_L0_bev.copy(),
                    L_current_bev=(float(L_now[0]), float(L_now[1])),
                    vel_rel_bev=(float(lat.vel_rel_bev[0]), float(lat.vel_rel_bev[1])),
                    vel_std=lat.vel_std,
                    exit_point_E=(float(exit_pt[0]), float(exit_pt[1])) if exit_pt is not None else None,
                    t_exit=t_exit,
                    t_exit_range=t_exit_range,
                    t_corridor_range=t_corr_range,
                    t_ego=t_ego,
                    t2_level=t2_level,
                    status=status,
                    L0_now_bev=(float(L0_now[0]), float(L0_now[1])),
                    d_lateral=d_lateral,
                    downgraded=downgraded,
                )
            )
        return outputs
