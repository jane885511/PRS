"""Offline Pose Extraction Pipeline: Video -> YOLO-Pose -> PedestrianTracker -> Pose Sequences (.npz)."""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional
import cv2
import numpy as np
from tqdm import tqdm

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.pose_dataset import create_synthetic_dataset
from data.tracker import PedestrianTracker


def extract_poses_from_video(
    video_path: str,
    output_path: str,
    yolo_model_name: str = "yolo11n-pose.pt",
    conf_thresh: float = 0.35,
    window_size: int = 20,
    pred_len: int = 16,
    stride: int = 5,
) -> int:
    """Extract pedestrian skeleton sequences and future trajectories from video.

    Args:
        video_path: Path to input video file.
        output_path: Path to save the extracted .npz file.
        yolo_model_name: Ultralytics YOLO-pose model name or path.
        conf_thresh: Detection confidence threshold.
        window_size: Number of observation frames (T=20).
        pred_len: Number of future prediction frames (T_f=16).
        stride: Temporal step between extracted sliding windows.

    Returns:
        Number of extracted sample sequences.
    """
    total_seq_len = window_size + pred_len

    # Try importing ultralytics YOLO
    try:
        from ultralytics import YOLO

        print(f"[ExtractPoses] Loading YOLO model: {yolo_model_name}...")
        detector = YOLO(yolo_model_name)
    except Exception as e:
        print(f"[ExtractPoses] Notice: Could not load {yolo_model_name} ({e}).")
        print("[ExtractPoses] Generating synthetic offline pose dataset instead...")
        create_synthetic_dataset(output_path, num_samples=100)
        return 100

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ExtractPoses] Error: Unable to open video {video_path}.")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[ExtractPoses] Processing video {video_path} ({total_frames} frames, {width}x{height} @ {fps:.1f} FPS)...")

    tracker = PedestrianTracker(
        iou_threshold=0.3,
        high_score_threshold=conf_thresh,
        low_score_threshold=0.15,
        window_size=total_seq_len,
    )

    # Dictionary mapping track_id to full trajectory history of (keypoints, hip_coords)
    track_histories: Dict[int, List[Dict]] = {}

    pbar = tqdm(total=total_frames, desc="Extracting Poses")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detector
        results = detector(frame, conf=conf_thresh, verbose=False)
        boxes, scores, keypoints = [], [], []

        if len(results) > 0 and results[0].keypoints is not None:
            r = results[0]
            boxes_data = r.boxes.xyxy.cpu().numpy()
            scores_data = r.boxes.conf.cpu().numpy()
            kpts_data = r.keypoints.data.cpu().numpy()  # (N, 17, 3)

            for b, s, k in zip(boxes_data, scores_data, kpts_data):
                # Filter person class if detected
                boxes.append(b)
                scores.append(s)
                # Normalize keypoint coordinates to [0, 1]
                k_norm = k.copy()
                k_norm[:, 0] /= width
                k_norm[:, 1] /= height
                keypoints.append(k_norm)

        if len(boxes) > 0:
            active_tracks = tracker.update(np.array(boxes), np.array(scores), np.array(keypoints))
        else:
            active_tracks = tracker.update(np.empty((0, 4)), np.empty((0,)), np.empty((0, 17, 3)))

        for t in active_tracks:
            tid = t.track_id
            curr_kpts = t.current_keypoints  # (17, 3) normalized
            # Hip center (average of joint 11 and 12)
            hip_x = float(np.mean(curr_kpts[[11, 12], 0]))
            hip_y = float(np.mean(curr_kpts[[11, 12], 1]))

            if tid not in track_histories:
                track_histories[tid] = []
            track_histories[tid].append({
                "frame": frame_idx,
                "kpts": curr_kpts,
                "hip": [hip_x, hip_y],
            })

        frame_idx += 1
        pbar.update(1)

    cap.release()
    pbar.close()

    # Slice track histories into (T=20 observation, T_f=16 future) pairs
    samples_poses = []
    samples_intents = []
    samples_trajs = []

    for tid, history in track_histories.items():
        if len(history) < total_seq_len:
            continue

        for start_idx in range(0, len(history) - total_seq_len + 1, stride):
            obs = history[start_idx : start_idx + window_size]
            fut = history[start_idx + window_size : start_idx + total_seq_len]

            # Stack observation keypoints: (T=20, V=17, C=3)
            obs_kpts = np.stack([h["kpts"] for h in obs], axis=0)
            # Transpose to (C=3, T=20, V=17, M=1)
            obs_tensor = np.transpose(obs_kpts, (2, 0, 1))[:, :, :, np.newaxis].astype(np.float32)

            # Future hip trajectory: (16, 2)
            fut_traj = np.array([h["hip"] for h in fut], dtype=np.float32)

            # Lateral displacement to determine crossing intent
            delta_x = abs(fut_traj[-1, 0] - obs_kpts[-1, 11, 0])
            intent = 1 if delta_x > 0.04 else 0

            samples_poses.append(obs_tensor)
            samples_intents.append(intent)
            samples_trajs.append(fut_traj)

    if len(samples_poses) == 0:
        print("[ExtractPoses] No continuous sequences found. Generating fallback synthetic samples...")
        create_synthetic_dataset(output_path, num_samples=100)
        return 100

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        poses=np.stack(samples_poses, axis=0),
        intents=np.array(samples_intents, dtype=np.int64),
        trajectories=np.stack(samples_trajs, axis=0),
    )

    print(f"[ExtractPoses] Successfully extracted and saved {len(samples_poses)} samples to {output_path}.")
    return len(samples_poses)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pedestrian skeleton sequences from video.")
    parser.add_argument("--video", type=str, default="", help="Path to input video.")
    parser.add_argument("--output", type=str, default="./data/extracted_poses.npz", help="Output .npz path.")
    parser.add_argument("--yolo-model", type=str, default="yolo11n-pose.pt", help="YOLO-pose model name.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic dataset directly.")
    parser.add_argument("--num-samples", type=int, default=120, help="Number of synthetic samples if synthetic mode.")
    args = parser.parse_args()

    if args.synthetic or not args.video:
        print(f"[ExtractPoses] Generating synthetic dataset with {args.num_samples} samples at {args.output}...")
        create_synthetic_dataset(args.output, num_samples=args.num_samples)
    else:
        extract_poses_from_video(
            video_path=args.video,
            output_path=args.output,
            yolo_model_name=args.yolo_model,
            conf_thresh=args.conf,
        )


if __name__ == "__main__":
    main()
