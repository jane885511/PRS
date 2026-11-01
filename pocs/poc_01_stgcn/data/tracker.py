"""Multi-pedestrian tracker using IoU and ByteTrack association for continuous skeleton history."""

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np


def compute_iou(boxA: np.ndarray, boxB: np.ndarray) -> float:
    """Compute Intersection over Union (IoU) between two bounding boxes [x1, y1, x2, y2]."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    areaA = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    union = areaA + areaB - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def compute_iou_matrix(boxesA: np.ndarray, boxesB: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between N boxesA and M boxesB."""
    N = len(boxesA)
    M = len(boxesB)
    iou_mat = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        for j in range(M):
            iou_mat[i, j] = compute_iou(boxesA[i], boxesB[j])
    return iou_mat


class PedestrianTrack:
    """Represents a single pedestrian tracklet across time."""

    def __init__(
        self,
        track_id: int,
        bbox: np.ndarray,
        score: float,
        keypoints: np.ndarray,
        window_size: int = 20,
    ) -> None:
        self.track_id = track_id
        self.bbox = np.array(bbox, dtype=np.float32)  # [x1, y1, x2, y2]
        self.score = float(score)
        self.window_size = window_size

        # Keypoints buffer: deque of shape (17, 3) where columns are (x, y, conf)
        self.keypoints_history: deque[np.ndarray] = deque(maxlen=window_size)
        self.bbox_history: deque[np.ndarray] = deque(maxlen=window_size)

        self.keypoints_history.append(np.array(keypoints, dtype=np.float32))
        self.bbox_history.append(np.array(bbox, dtype=np.float32))

        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.is_confirmed = False

        # Constant-velocity state (frame units): EMA-smoothed center velocity.
        self.velocity = np.zeros(2, dtype=np.float32)  # (vx, vy) per frame
        self._velocity_ready = False

    def _center(self, bbox: np.ndarray) -> np.ndarray:
        return np.array([(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5], dtype=np.float32)

    def update(self, bbox: np.ndarray, score: float, keypoints: np.ndarray) -> None:
        """Update tracklet state with a newly associated detection."""
        new_c = self._center(bbox)
        old_c = self._center(self.bbox)
        # Velocity measured over the actual elapsed gap (handles missed frames cleanly).
        gap = max(1, self.age - getattr(self, "_last_update_age", self.age - 1))
        measured_v = (new_c - old_c) / gap
        alpha = 1.0 if not self._velocity_ready else 0.6  # first obs: adopt fully, then EMA
        self.velocity = alpha * measured_v + (1 - alpha) * self.velocity
        self._velocity_ready = True
        self._last_update_age = self.age

        self.bbox = np.array(bbox, dtype=np.float32)
        self.score = float(score)
        self.keypoints_history.append(np.array(keypoints, dtype=np.float32))
        self.bbox_history.append(np.array(bbox, dtype=np.float32))

        self.hits += 1
        self.age += 1
        self.time_since_update = 0
        if self.hits >= 3:
            self.is_confirmed = True

    def mark_missed(self) -> None:
        """Advance time without detection: extrapolate bbox by damped velocity."""
        self.age += 1
        self.time_since_update += 1
        # Extrapolate: move bbox by (damped) velocity so matching can re-acquire a moving target.
        damping = 0.85 ** self.time_since_update  # confidence in the velocity decays over time
        dx, dy = self.velocity * damping
        w, h = self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]
        cx, cy = (self.bbox[0] + self.bbox[2]) * 0.5 + dx, (self.bbox[1] + self.bbox[3]) * 0.5 + dy
        self.bbox = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)

    @property
    def current_keypoints(self) -> np.ndarray:
        """Return the most recent keypoints array of shape (17, 3)."""
        return self.keypoints_history[-1]

    def get_pose_sequence(self) -> np.ndarray:
        """Return a standardized temporal pose sequence array of shape (C, T, V) = (3, window_size, 17).

        If the buffer has fewer than window_size frames, front-pads with the oldest frame.
        """
        poses = list(self.keypoints_history)
        if len(poses) < self.window_size:
            pad_count = self.window_size - len(poses)
            poses = [poses[0]] * pad_count + poses

        # Stack into (T, 17, 3)
        stacked = np.stack(poses, axis=0)  # (T=20, V=17, C=3)
        # Transpose to (C=3, T=20, V=17)
        seq = np.transpose(stacked, (2, 0, 1)).astype(np.float32)
        return seq


class PedestrianTracker:
    """Lightweight multi-object tracker for pedestrians using two-stage ByteTrack-style matching."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        high_score_threshold: float = 0.45,
        low_score_threshold: float = 0.15,
        max_lost_frames: int = 30,
        min_hits: int = 3,
        window_size: int = 20,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.high_score_threshold = high_score_threshold
        self.low_score_threshold = low_score_threshold
        self.max_lost_frames = max_lost_frames
        self.min_hits = min_hits
        self.window_size = window_size

        self.tracks: List[PedestrianTrack] = []
        self._next_id = 1

    def update(
        self,
        bboxes: np.ndarray,
        scores: np.ndarray,
        keypoints: np.ndarray,
    ) -> List[PedestrianTrack]:
        """Update tracker with frame detections.

        Args:
            bboxes: Array of shape (D, 4) with [x1, y1, x2, y2].
            scores: Array of shape (D,) with detection confidence scores.
            keypoints: Array of shape (D, 17, 3) with (x, y, conf) keypoints.

        Returns:
            List of active confirmed tracks in the current frame.
        """
        num_dets = len(bboxes)
        if num_dets == 0:
            for t in self.tracks:
                t.mark_missed()
            self._cleanup()
            return [t for t in self.tracks if t.is_confirmed and t.time_since_update == 0]

        # Partition detections into high and low score sets
        high_idx = [i for i, s in enumerate(scores) if s >= self.high_score_threshold]
        low_idx = [i for i, s in enumerate(scores) if self.low_score_threshold <= s < self.high_score_threshold]

        # 1. Match high-confidence detections with existing tracks
        matched_tracks_1, unmatched_tracks, unmatched_dets_1 = self._associate(
            track_indices=list(range(len(self.tracks))),
            det_indices=high_idx,
            bboxes=bboxes,
            iou_thresh=self.iou_threshold,
        )

        for t_idx, d_idx in matched_tracks_1:
            self.tracks[t_idx].update(bboxes[d_idx], scores[d_idx], keypoints[d_idx])

        # 2. Match remaining tracks with low-confidence detections
        matched_tracks_2, unmatched_tracks_final, _ = self._associate(
            track_indices=unmatched_tracks,
            det_indices=low_idx,
            bboxes=bboxes,
            iou_thresh=self.iou_threshold * 0.7,
        )

        for t_idx, d_idx in matched_tracks_2:
            self.tracks[t_idx].update(bboxes[d_idx], scores[d_idx], keypoints[d_idx])

        # 3. Mark remaining tracks as missed
        for t_idx in unmatched_tracks_final:
            self.tracks[t_idx].mark_missed()

        # 4. Initiate new tracks for unmatched high-confidence detections
        for d_idx in unmatched_dets_1:
            new_track = PedestrianTrack(
                track_id=self._next_id,
                bbox=bboxes[d_idx],
                score=scores[d_idx],
                keypoints=keypoints[d_idx],
                window_size=self.window_size,
            )
            self._next_id += 1
            self.tracks.append(new_track)

        self._cleanup()
        return [t for t in self.tracks if t.is_confirmed and t.time_since_update == 0]

    def _associate(
        self,
        track_indices: List[int],
        det_indices: List[int],
        bboxes: np.ndarray,
        iou_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Greedy IoU bipartite matching."""
        if not track_indices or not det_indices:
            return [], track_indices, det_indices

        track_boxes = np.array([self.tracks[t].bbox for t in track_indices], dtype=np.float32)
        det_boxes = np.array([bboxes[d] for d in det_indices], dtype=np.float32)

        iou_matrix = compute_iou_matrix(track_boxes, det_boxes)

        matched: List[Tuple[int, int]] = []
        matched_tracks = set()
        matched_dets = set()

        # Sort pairs by IoU in descending order
        flat_indices = np.argsort(-iou_matrix.ravel())
        for idx in flat_indices:
            row = int(idx // len(det_indices))
            col = int(idx % len(det_indices))
            iou_val = iou_matrix[row, col]

            if iou_val < iou_thresh:
                break
            if row in matched_tracks or col in matched_dets:
                continue

            matched_tracks.add(row)
            matched_dets.add(col)
            matched.append((track_indices[row], det_indices[col]))

        unmatched_tracks = [track_indices[i] for i in range(len(track_indices)) if i not in matched_tracks]
        unmatched_dets = [det_indices[j] for j in range(len(det_indices)) if j not in matched_dets]

        return matched, unmatched_tracks, unmatched_dets

    def _cleanup(self) -> None:
        """Remove dead tracks exceeding maximum lost frames."""
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost_frames]
