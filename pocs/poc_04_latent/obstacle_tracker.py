"""Cross-frame obstacle & enhanced pedestrian trackers with ego-motion-compensated BEV kinematics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from pocs.common.contracts import (
    ObjDetection,
    ObstacleTrack,
    PedDetection,
    PedestrianTrackState,
)
from pocs.poc_02_geometry.footprint import estimate_footprint_bev
from pocs.poc_02_geometry.ipm import PinholeIPM


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    xa = max(float(box_a[0]), float(box_b[0]))
    ya = max(float(box_a[1]), float(box_b[1]))
    xb = min(float(box_a[2]), float(box_b[2]))
    yb = min(float(box_a[3]), float(box_b[3]))
    iw = max(0.0, xb - xa)
    ih = max(0.0, yb - ya)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (float(box_a[2]) - float(box_a[0])) * (float(box_a[3]) - float(box_a[1])))
    area_b = max(0.0, (float(box_b[2]) - float(box_b[0])) * (float(box_b[3]) - float(box_b[1])))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-9 else 0.0


def _greedy_iou_match(
    track_boxes: List[np.ndarray],
    det_boxes: List[np.ndarray],
    iou_thresh: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    n_t = len(track_boxes)
    n_d = len(det_boxes)
    if n_t == 0 or n_d == 0:
        return [], list(range(n_t)), list(range(n_d))

    iou_mat = np.zeros((n_t, n_d), dtype=np.float64)
    for i in range(n_t):
        for j in range(n_d):
            iou_mat[i, j] = compute_iou(track_boxes[i], det_boxes[j])

    matched: List[Tuple[int, int]] = []
    used_t = set()
    used_d = set()
    for flat in np.argsort(-iou_mat.ravel()):
        r = int(flat // n_d)
        c = int(flat % n_d)
        if iou_mat[r, c] < iou_thresh:
            break
        if r in used_t or c in used_d:
            continue
        used_t.add(r)
        used_d.add(c)
        matched.append((r, c))

    unmatched_t = [i for i in range(n_t) if i not in used_t]
    unmatched_d = [j for j in range(n_d) if j not in used_d]
    return matched, unmatched_t, unmatched_d


@dataclass
class _InternalObstacle:
    obstacle_id: int
    cls_name: str
    bbox_px: np.ndarray
    score: float
    gt_id: Optional[int]
    pos_bev: Optional[Tuple[float, float]] = None
    footprint_bev: Optional[np.ndarray] = None
    prior_clamped: bool = False
    is_static: bool = False
    has_person: bool = False
    latent_id: Optional[int] = None
    vel_bev_world: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel_bev_ego: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    world_history: deque = field(default_factory=lambda: deque(maxlen=20))
    obs_count: int = 1
    time_since_update: int = 0
    vel_ready: bool = False


class ObstacleTracker:
    """Multi-frame obstacle tracker maintaining IDs, static/dynamic classification, and TTC_obs."""

    def __init__(
        self,
        iou_thresh: float = 0.30,
        max_lost_frames: int = 15,
        static_disp_eps: float = 0.30,
        static_speed_eps: float = 0.20,
        static_frames: int = 15,
        corridor_half_total: float = 1.2,
    ) -> None:
        self.iou_thresh = iou_thresh
        self.max_lost_frames = max_lost_frames
        self.static_disp_eps = static_disp_eps
        self.static_speed_eps = static_speed_eps
        self.static_frames = static_frames
        self.corridor_half_total = corridor_half_total

        self._tracks: List[_InternalObstacle] = []
        self._next_id = 1
        self._ego_y_accum = 0.0
        self._last_ts: Optional[float] = None

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._ego_y_accum = 0.0
        self._last_ts = None

    def _update_kinematics(
        self,
        tr: _InternalObstacle,
        frame_ts: float,
        v_ego: Optional[float],
    ) -> None:
        if tr.pos_bev is None:
            return
        pos_w = np.array(
            [tr.pos_bev[0], tr.pos_bev[1] + self._ego_y_accum],
            dtype=np.float64,
        )
        tr.world_history.append((frame_ts, pos_w))

        if len(tr.world_history) >= 2:
            k = min(len(tr.world_history) - 1, 3)
            t_prev, p_prev = tr.world_history[-1 - k]
            dt_span = frame_ts - t_prev
            if dt_span > 1e-4:
                inst_v = (pos_w - p_prev) / dt_span
                if not tr.vel_ready:
                    tr.vel_bev_world = inst_v
                    tr.vel_ready = True
                else:
                    tr.vel_bev_world = 0.45 * inst_v + 0.55 * tr.vel_bev_world

        if v_ego is not None:
            tr.vel_bev_ego = np.array(
                [tr.vel_bev_world[0], tr.vel_bev_world[1] - float(v_ego)],
                dtype=np.float64,
            )
        else:
            tr.vel_bev_ego = tr.vel_bev_world.copy()

        # Check static status over static_frames window
        if len(tr.world_history) >= self.static_frames and v_ego is not None:
            pts = np.array([item[1] for item in list(tr.world_history)[-self.static_frames:]], dtype=np.float64)
            disp = float(np.linalg.norm(pts[-1] - pts[0]))
            speed_w = float(np.linalg.norm(tr.vel_bev_world))
            tr.is_static = (disp < self.static_disp_eps) and (speed_w < self.static_speed_eps)
        else:
            tr.is_static = False

    def _compute_collision_ttc(
        self,
        tr: _InternalObstacle,
        v_ego: Optional[float],
    ) -> Tuple[Optional[float], bool]:
        if tr.footprint_bev is None or v_ego is None or v_ego <= 0.1:
            return None, False
        verts = tr.footprint_bev
        x_min = float(np.min(verts[:, 0]))
        x_max = float(np.max(verts[:, 0]))
        y_near = float(np.min(verts[:, 1]))
        y_far = float(np.max(verts[:, 1]))

        in_corridor = (
            x_min <= self.corridor_half_total
            and x_max >= -self.corridor_half_total
            and y_far > 0.0
        )
        if not in_corridor:
            return None, False

        y_dist = max(0.0, y_near)
        if tr.is_static:
            return float(y_dist / float(v_ego)), True

        if not tr.vel_ready:
            return None, True
        closing_v = -float(tr.vel_bev_ego[1])
        if closing_v <= 0.1:
            return None, True
        return float(y_dist / closing_v), True

    def update(
        self,
        detections: List[ObjDetection],
        ipm: Optional[PinholeIPM],
        frame_ts: float,
        v_ego: Optional[float],
    ) -> List[ObstacleTrack]:
        if self._last_ts is not None and v_ego is not None:
            dt = max(0.0, frame_ts - self._last_ts)
            self._ego_y_accum += float(v_ego) * dt
        self._last_ts = frame_ts

        track_boxes = [t.bbox_px for t in self._tracks]
        det_boxes = [np.asarray(d.bbox_px, dtype=np.float64) for d in detections]

        matched, unmatched_t, unmatched_d = _greedy_iou_match(
            track_boxes, det_boxes, self.iou_thresh
        )

        for t_idx, d_idx in matched:
            tr = self._tracks[t_idx]
            det = detections[d_idx]
            tr.bbox_px = np.asarray(det.bbox_px, dtype=np.float64)
            tr.cls_name = det.cls_name
            tr.score = float(det.score)
            tr.gt_id = det.sim_gt_id
            tr.obs_count += 1
            tr.time_since_update = 0
            if ipm is not None:
                fp, center, clamped = estimate_footprint_bev(ipm, tr.bbox_px, tr.cls_name)
                tr.footprint_bev = fp
                tr.pos_bev = center
                tr.prior_clamped = clamped
                self._update_kinematics(tr, frame_ts, v_ego)
            else:
                tr.footprint_bev = None
                tr.pos_bev = None
                tr.prior_clamped = False

        for t_idx in unmatched_t:
            self._tracks[t_idx].time_since_update += 1

        for d_idx in unmatched_d:
            det = detections[d_idx]
            bbox = np.asarray(det.bbox_px, dtype=np.float64)
            fp = None
            center = None
            clamped = False
            if ipm is not None:
                fp, center, clamped = estimate_footprint_bev(ipm, bbox, det.cls_name)
            tr = _InternalObstacle(
                obstacle_id=self._next_id,
                cls_name=det.cls_name,
                bbox_px=bbox,
                score=float(det.score),
                gt_id=det.sim_gt_id,
                pos_bev=center,
                footprint_bev=fp,
                prior_clamped=clamped,
            )
            self._next_id += 1
            if ipm is not None:
                self._update_kinematics(tr, frame_ts, v_ego)
            self._tracks.append(tr)

        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_lost_frames]

        outputs: List[ObstacleTrack] = []
        for tr in self._tracks:
            if tr.time_since_update > 0:
                continue
            ttc_obs, in_corr = self._compute_collision_ttc(tr, v_ego)
            outputs.append(
                ObstacleTrack(
                    obstacle_id=tr.obstacle_id,
                    cls_name=tr.cls_name,
                    bbox_px=tr.bbox_px.copy(),
                    score=tr.score,
                    is_static=tr.is_static,
                    pos_bev=tr.pos_bev,
                    vel_bev_ego=(float(tr.vel_bev_ego[0]), float(tr.vel_bev_ego[1])),
                    footprint_bev=tr.footprint_bev.copy() if tr.footprint_bev is not None else None,
                    corner_C_bev=None,
                    has_person=tr.has_person,
                    latent_id=tr.latent_id,
                    collision_ttc=ttc_obs,
                    hypo_level="none",
                    v_req=None,
                    v_range=None,
                    prior_clamped=tr.prior_clamped,
                    gt_id=tr.gt_id,
                    vel_bev_world=(float(tr.vel_bev_world[0]), float(tr.vel_bev_world[1])),
                    in_corridor=in_corr,
                )
            )
        return outputs

    def set_latent_binding(
        self,
        obstacle_id: int,
        has_person: bool,
        latent_id: Optional[int],
    ) -> None:
        for tr in self._tracks:
            if tr.obstacle_id == obstacle_id:
                tr.has_person = bool(has_person)
                tr.latent_id = latent_id
                return


@dataclass
class _InternalPedTrack:
    track_id: int
    bbox_px: np.ndarray
    score: float
    kps_px: np.ndarray
    kps_norm: np.ndarray
    gt_id: Optional[int]
    p_cross: Optional[float]
    pos_bev: Optional[Tuple[float, float]] = None
    prior_clamped: bool = False
    vel_px: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel_bev_world: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel_bev_ego: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel_std: float = 0.0
    heading: float = 0.0
    facing: str = "UNKNOWN"
    status: str = "ACTIVE"  # ACTIVE | COASTING | OCCLUDED
    hits: int = 1
    age: int = 1
    obs_frames: int = 1
    time_since_update: int = 0
    is_confirmed: bool = False
    last_seen_ts: float = 0.0
    last_obs_ts: float = 0.0
    vel_px_ready: bool = False
    vel_bev_ready: bool = False
    world_history: deque = field(default_factory=lambda: deque(maxlen=20))
    speed_history: deque = field(default_factory=lambda: deque(maxlen=10))
    kps_history: deque = field(default_factory=lambda: deque(maxlen=20))


class EnhancedPedestrianTracker:
    """Two-stage ByteTrack pedestrian tracker with 75-frame coasting and BEV kinematics."""

    def __init__(
        self,
        iou_threshold: float = 0.30,
        high_score_threshold: float = 0.45,
        low_score_threshold: float = 0.15,
        max_lost_frames: int = 75,
        min_hits: int = 3,
        window_size: int = 20,
        kp_conf_thresh: float = 0.30,
        corridor_half_total: float = 1.2,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.high_score_threshold = high_score_threshold
        self.low_score_threshold = low_score_threshold
        self.max_lost_frames = max_lost_frames
        self.min_hits = min_hits
        self.window_size = window_size
        self.kp_conf_thresh = kp_conf_thresh
        self.corridor_half_total = corridor_half_total

        self.tracks: List[_InternalPedTrack] = []
        self._next_id = 1
        self._ego_y_accum = 0.0
        self._last_ts: Optional[float] = None

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._ego_y_accum = 0.0
        self._last_ts = None

    @staticmethod
    def _box_center(bbox: np.ndarray) -> np.ndarray:
        return np.array(
            [0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3]))],
            dtype=np.float64,
        )

    @staticmethod
    def _estimate_facing(kps_px: np.ndarray, bbox_px: np.ndarray, vel_world: np.ndarray) -> str:
        bbox_h = max(1.0, float(bbox_px[3] - bbox_px[1]))
        if len(kps_px) >= 13 and kps_px[5, 2] >= 0.3 and kps_px[6, 2] >= 0.3:
            shoulder_dx = abs(float(kps_px[5, 0] - kps_px[6, 0]))
            if shoulder_dx < 0.18 * bbox_h:
                if float(vel_world[0]) < -0.15:
                    return "SIDE_LEFT"
                if float(vel_world[0]) > 0.15:
                    return "SIDE_RIGHT"
                return "SIDE"
            return "FRONT_OR_BACK"
        return "UNKNOWN"

    def _update_observed_track(
        self,
        tr: _InternalPedTrack,
        det: PedDetection,
        ipm: Optional[PinholeIPM],
        frame_ts: float,
        v_ego: Optional[float],
    ) -> None:
        new_bbox = np.asarray(det.bbox_px, dtype=np.float64)
        old_c = self._box_center(tr.bbox_px)
        new_c = self._box_center(new_bbox)
        gap_frames = max(1, tr.time_since_update + 1)
        measured_px_v = (new_c - old_c) / float(gap_frames)
        tr.vel_px = measured_px_v if not tr.vel_px_ready else (0.6 * measured_px_v + 0.4 * tr.vel_px)
        tr.vel_px_ready = True

        tr.bbox_px = new_bbox
        tr.score = float(det.score)
        tr.kps_px = np.asarray(det.kps_px, dtype=np.float64)
        tr.kps_norm = np.asarray(det.kps_norm, dtype=np.float64)
        tr.kps_history.append(tr.kps_norm)
        tr.gt_id = det.sim_gt_id if det.sim_gt_id is not None else tr.gt_id
        tr.p_cross = det.sim_p_cross if det.sim_p_cross is not None else tr.p_cross
        tr.hits += 1
        tr.obs_frames += 1
        tr.age += 1
        tr.time_since_update = 0
        tr.last_seen_ts = frame_ts
        tr.last_obs_ts = frame_ts
        tr.status = "ACTIVE"
        if tr.hits >= self.min_hits:
            tr.is_confirmed = True

        if ipm is not None:
            mean_kp = float(np.mean(tr.kps_px[:, 2])) if len(tr.kps_px) > 0 else 0.0
            ankles_vis = (
                len(tr.kps_px) >= 17
                and float(tr.kps_px[15, 2]) >= self.kp_conf_thresh
                and float(tr.kps_px[16, 2]) >= self.kp_conf_thresh
            )
            contact = ipm.pedestrian_contact_pixel(tr.bbox_px, tr.kps_px, self.kp_conf_thresh)
            diff_th = 0.25 if ankles_vis else 0.20
            pos_bev, clamped = ipm.estimate_bev_with_prior(contact, tr.bbox_px, "person", diff_thresh=diff_th)
            tr.pos_bev = pos_bev
            tr.prior_clamped = clamped
            clean_obs = ankles_vis and mean_kp >= 0.70 and not clamped
            if pos_bev is not None and (clean_obs or not tr.vel_bev_ready):
                pos_w = np.array([pos_bev[0], pos_bev[1] + self._ego_y_accum], dtype=np.float64)
                tr.world_history.append((frame_ts, pos_w))
                if len(tr.world_history) >= 2:
                    k = min(len(tr.world_history) - 1, 3)
                    t_prev, p_prev = tr.world_history[-1 - k]
                    dt_span = frame_ts - t_prev
                    if dt_span > 1e-4:
                        inst_v = (pos_w - p_prev) / dt_span
                        if not tr.vel_bev_ready:
                            tr.vel_bev_world = inst_v
                            tr.vel_bev_ready = True
                        else:
                            tr.vel_bev_world = 0.5 * inst_v + 0.5 * tr.vel_bev_world
                        tr.speed_history.append(float(np.linalg.norm(inst_v)))
                        if len(tr.speed_history) >= 2:
                            tr.vel_std = float(np.std(list(tr.speed_history)))
                        else:
                            tr.vel_std = 0.1
                        tr.heading = float(math.atan2(tr.vel_bev_world[0], tr.vel_bev_world[1]))
            elif not clean_obs and tr.vel_bev_ready and len(tr.world_history) > 0:
                # Propagate clean pre-occlusion position so partial bbox cropping doesn't bias L0
                t_last, p_last = tr.world_history[-1]
                dt_prop = max(0.0, frame_ts - t_last)
                p_prop = p_last + tr.vel_bev_world * dt_prop
                tr.pos_bev = (float(p_prop[0]), float(p_prop[1] - self._ego_y_accum))
        else:
            tr.pos_bev = None
            tr.prior_clamped = False

        if v_ego is not None:
            tr.vel_bev_ego = np.array(
                [tr.vel_bev_world[0], tr.vel_bev_world[1] - float(v_ego)],
                dtype=np.float64,
            )
        else:
            tr.vel_bev_ego = tr.vel_bev_world.copy()
        tr.facing = self._estimate_facing(tr.kps_px, tr.bbox_px, tr.vel_bev_world)

    def _mark_missed(
        self,
        tr: _InternalPedTrack,
        dt: float,
        v_ego: Optional[float],
    ) -> None:
        tr.age += 1
        tr.time_since_update += 1
        if tr.status != "OCCLUDED":
            tr.status = "COASTING"

        damping = 0.85 ** tr.time_since_update
        dx_px, dy_px = tr.vel_px * damping
        w = tr.bbox_px[2] - tr.bbox_px[0]
        h = tr.bbox_px[3] - tr.bbox_px[1]
        cx = 0.5 * (tr.bbox_px[0] + tr.bbox_px[2]) + dx_px
        cy = 0.5 * (tr.bbox_px[1] + tr.bbox_px[3]) + dy_px
        tr.bbox_px = np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)

        if tr.pos_bev is not None and dt > 0.0:
            ve = float(v_ego) if v_ego is not None else 0.0
            nx = tr.pos_bev[0] + tr.vel_bev_world[0] * dt
            ny = tr.pos_bev[1] + (tr.vel_bev_world[1] - ve) * dt
            tr.pos_bev = (float(nx), float(ny))

    def set_track_status(self, track_id: int, status: str) -> None:
        for tr in self.tracks:
            if tr.track_id == track_id:
                tr.status = status
                return

    def reattach_track_id(self, new_track_id: int, old_track_id: int) -> None:
        """Transfer old_track_id and accumulated history onto a re-emerged active track (C3)."""
        if new_track_id == old_track_id:
            self.set_track_status(old_track_id, "ACTIVE")
            return
        new_tr = next((t for t in self.tracks if t.track_id == new_track_id), None)
        old_tr = next((t for t in self.tracks if t.track_id == old_track_id), None)
        if new_tr is None:
            return
        if old_tr is not None:
            new_tr.obs_frames += old_tr.obs_frames
            new_tr.hits = max(new_tr.hits, old_tr.hits)
            new_tr.is_confirmed = True
            self.tracks = [t for t in self.tracks if t.track_id != old_track_id]
        new_tr.track_id = old_track_id
        new_tr.status = "ACTIVE"

    def update(
        self,
        detections: List[PedDetection],
        ipm: Optional[PinholeIPM],
        frame_ts: float,
        v_ego: Optional[float],
    ) -> List[PedestrianTrackState]:
        dt = 0.0
        if self._last_ts is not None:
            dt = max(0.0, frame_ts - self._last_ts)
            if v_ego is not None:
                self._ego_y_accum += float(v_ego) * dt
        self._last_ts = frame_ts

        if len(detections) == 0:
            for tr in self.tracks:
                self._mark_missed(tr, dt, v_ego)
        else:
            high_idx = [i for i, d in enumerate(detections) if d.score >= self.high_score_threshold]
            low_idx = [
                i for i, d in enumerate(detections)
                if self.low_score_threshold <= d.score < self.high_score_threshold
            ]

            t_boxes = [t.bbox_px for t in self.tracks]
            high_boxes = [np.asarray(detections[i].bbox_px, dtype=np.float64) for i in high_idx]
            m1, un_t1, un_d1 = _greedy_iou_match(t_boxes, high_boxes, self.iou_threshold)

            for t_idx, hi_pos in m1:
                self._update_observed_track(self.tracks[t_idx], detections[high_idx[hi_pos]], ipm, frame_ts, v_ego)

            rem_t_boxes = [self.tracks[i].bbox_px for i in un_t1]
            low_boxes = [np.asarray(detections[i].bbox_px, dtype=np.float64) for i in low_idx]
            m2, un_t2, _ = _greedy_iou_match(rem_t_boxes, low_boxes, self.iou_threshold * 0.7)

            for rem_pos, lo_pos in m2:
                t_idx = un_t1[rem_pos]
                d_idx = low_idx[lo_pos]
                self._update_observed_track(self.tracks[t_idx], detections[d_idx], ipm, frame_ts, v_ego)

            for rem_pos in un_t2:
                self._mark_missed(self.tracks[un_t1[rem_pos]], dt, v_ego)

            for hi_pos in un_d1:
                det = detections[high_idx[hi_pos]]
                bbox = np.asarray(det.bbox_px, dtype=np.float64)
                kps_px = np.asarray(det.kps_px, dtype=np.float64)
                kps_norm = np.asarray(det.kps_norm, dtype=np.float64)
                tr = _InternalPedTrack(
                    track_id=self._next_id,
                    bbox_px=bbox,
                    score=float(det.score),
                    kps_px=kps_px,
                    kps_norm=kps_norm,
                    gt_id=det.sim_gt_id,
                    p_cross=det.sim_p_cross,
                    last_seen_ts=frame_ts,
                    last_obs_ts=frame_ts,
                )
                tr.kps_history.append(kps_norm)
                self._next_id += 1
                if ipm is not None:
                    ankles_vis = (
                        len(kps_px) >= 17
                        and float(kps_px[15, 2]) >= self.kp_conf_thresh
                        and float(kps_px[16, 2]) >= self.kp_conf_thresh
                    )
                    contact = ipm.pedestrian_contact_pixel(bbox, kps_px, self.kp_conf_thresh)
                    diff_th = 0.25 if ankles_vis else 0.20
                    pos_bev, clamped = ipm.estimate_bev_with_prior(contact, bbox, "person", diff_thresh=diff_th)
                    tr.pos_bev = pos_bev
                    tr.prior_clamped = clamped
                    if pos_bev is not None:
                        pos_w = np.array([pos_bev[0], pos_bev[1] + self._ego_y_accum], dtype=np.float64)
                        tr.world_history.append((frame_ts, pos_w))
                self.tracks.append(tr)

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost_frames]

        out: List[PedestrianTrackState] = []
        for tr in self.tracks:
            if not tr.is_confirmed:
                continue
            traj_bev = None
            traj_px = None
            if tr.pos_bev is not None and tr.vel_bev_ready:
                dts = np.arange(1, 17, dtype=np.float64) / 30.0
                traj_bev = np.column_stack(
                    [
                        tr.pos_bev[0] + tr.vel_bev_world[0] * dts,
                        tr.pos_bev[1] + tr.vel_bev_ego[1] * dts,
                    ]
                )
                if ipm is not None:
                    pts3 = np.column_stack([traj_bev[:, 0], traj_bev[:, 1], np.zeros(len(dts))])
                    uv, valid = ipm.project_points_3d_to_pixel(pts3)
                    if np.all(valid):
                        traj_px = uv

            in_corr = tr.pos_bev is not None and abs(tr.pos_bev[0]) <= self.corridor_half_total
            out.append(
                PedestrianTrackState(
                    track_id=tr.track_id,
                    bbox_px=tr.bbox_px.copy(),
                    kps_px=tr.kps_px.copy(),
                    kps_norm=tr.kps_norm.copy(),
                    pos_bev=tr.pos_bev,
                    vel_bev_ego=(float(tr.vel_bev_ego[0]), float(tr.vel_bev_ego[1])),
                    vel_bev_world=(float(tr.vel_bev_world[0]), float(tr.vel_bev_world[1])),
                    vel_std=tr.vel_std,
                    heading=tr.heading,
                    facing=tr.facing,
                    p_cross=tr.p_cross,
                    traj_px=traj_px,
                    traj_bev=traj_bev,
                    ttc=None,
                    hits=tr.hits,
                    age=tr.age,
                    time_since_update=tr.time_since_update,
                    status=tr.status,
                    obs_frames=tr.obs_frames,
                    gt_id=tr.gt_id,
                    in_corridor=in_corr,
                    prior_clamped=tr.prior_clamped,
                    score=tr.score,
                )
            )
        return out
