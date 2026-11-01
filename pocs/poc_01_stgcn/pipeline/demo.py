"""Real-time pedestrian action and trajectory prediction demo.

Supports:
1. Video file or webcam input with YOLO-pose + Tracker + ST-GCN.
2. Synthetic animated simulation mode when no video/camera is attached.
"""

import argparse
from pathlib import Path
import sys
from typing import Optional, Tuple
import cv2
import numpy as np
import torch

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.pose_dataset import generate_synthetic_sample
from data.tracker import PedestrianTracker
from models.stgcn import STGCN
from utils.visualization import draw_pedestrian_prediction


def run_demo(
    video_source: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    output_path: Optional[str] = "output_demo.mp4",
    yolo_model_name: str = "yolo11n-pose.pt",
    conf_thresh: float = 0.35,
    device: str = "cpu",
    synthetic_mode: bool = False,
    num_synthetic_frames: int = 60,
    show_window: bool = False,
) -> None:
    """Run pedestrian prediction demo pipeline."""
    # 1. Initialize ST-GCN Model
    model = STGCN(
        in_channels=3,
        num_joints=17,
        window_size=20,
        pred_len=16,
        num_classes=2,
    ).to(device)
    model.eval()

    if checkpoint_path and Path(checkpoint_path).exists():
        print(f"[Demo] Loading trained checkpoint: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "model_state_dict" in state:
            sd = state["model_state_dict"]
        elif "model" in state:
            sd = state["model"]
        else:
            sd = state
        model.load_state_dict(sd)
    else:
        print("[Demo] Notice: Running with initialized model weights (no trained checkpoint specified).")

    # 2. Determine mode: Video vs. Synthetic Simulation
    use_synthetic = synthetic_mode or (video_source is None) or (not Path(str(video_source)).exists() and not str(video_source).isdigit())

    if use_synthetic:
        print("[Demo] Running in Synthetic Simulation Mode with dynamic animated pedestrians...")
        _run_synthetic_demo(
            model=model,
            device=device,
            output_path=output_path,
            num_frames=num_synthetic_frames,
            show_window=show_window,
        )
    else:
        print(f"[Demo] Running on video source: {video_source}...")
        _run_video_demo(
            video_source=video_source,
            model=model,
            device=device,
            output_path=output_path,
            yolo_model_name=yolo_model_name,
            conf_thresh=conf_thresh,
            show_window=show_window,
        )


def _run_synthetic_demo(
    model: torch.nn.Module,
    device: str,
    output_path: Optional[str],
    num_frames: int = 60,
    show_window: bool = False,
) -> None:
    """Generate animated street simulation with 2 synthetic pedestrians to test full pipeline forward pass."""
    W, H = 1280, 720
    fps = 20.0

    video_writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    tracker = PedestrianTracker(window_size=20)

    # Pre-generate 2 simulated pedestrian trajectories (one crossing, one standing/walking straight)
    p1_seq, p1_intent, _ = generate_synthetic_sample(window_size=num_frames, pred_len=16, is_crossing=True)
    p2_seq, p2_intent, _ = generate_synthetic_sample(window_size=num_frames, pred_len=16, is_crossing=False)

    print(f"[Demo] Processing {num_frames} synthetic simulation frames...")

    with torch.no_grad():
        for f in range(num_frames):
            # Create synthetic dashcam road backdrop
            frame = np.full((H, W, 3), 45, dtype=np.uint8)  # Asphalt road
            # Road lane markings
            cv2.line(frame, (W // 2, int(H * 0.4)), (W // 2, H), (255, 255, 255), 4, lineType=cv2.LINE_AA)
            cv2.line(frame, (int(W * 0.2), H), (int(W * 0.45), int(H * 0.4)), (0, 200, 255), 3)
            cv2.line(frame, (int(W * 0.8), H), (int(W * 0.55), int(H * 0.4)), (0, 200, 255), 3)

            # Extract current keypoints in absolute pixel coordinates
            kpts1 = p1_seq[:, f, :, 0].T.copy()  # (17, 3)
            kpts2 = p2_seq[:, f, :, 0].T.copy()  # (17, 3)

            kpts1_px = kpts1.copy()
            kpts1_px[:, 0] *= W
            kpts1_px[:, 1] *= H

            kpts2_px = kpts2.copy()
            kpts2_px[:, 0] *= W
            kpts2_px[:, 1] *= H

            # Bounding boxes
            box1 = [
                float(np.min(kpts1_px[:, 0]) - 20),
                float(np.min(kpts1_px[:, 1]) - 20),
                float(np.max(kpts1_px[:, 0]) + 20),
                float(np.max(kpts1_px[:, 1]) + 20),
            ]
            box2 = [
                float(np.min(kpts2_px[:, 0]) - 20),
                float(np.min(kpts2_px[:, 1]) - 20),
                float(np.max(kpts2_px[:, 0]) + 20),
                float(np.max(kpts2_px[:, 1]) + 20),
            ]

            boxes = np.array([box1, box2], dtype=np.float32)
            scores = np.array([0.95, 0.92], dtype=np.float32)
            kpts_all = np.array([kpts1, kpts2], dtype=np.float32)

            # Update tracker
            active_tracks = tracker.update(boxes, scores, kpts_all)

            # Run ST-GCN prediction on each track
            for t in active_tracks:
                # Pose sequence (3, 20, 17)
                seq = t.get_pose_sequence()
                # Tensor shape (1, 3, 20, 17, 1)
                tensor_in = torch.from_numpy(seq).unsqueeze(0).unsqueeze(-1).float().to(device)

                # Forward pass
                out = model(tensor_in)  # shape (1, 34)
                intent_logits = out[:, :2]
                intent_prob = float(torch.softmax(intent_logits, dim=-1)[0, 1].item())
                traj_pred = out[:, 2:].view(16, 2).detach().cpu().numpy()

                # Anchor trajectory to the person: model output is absolute but only implicitly
                # anchored — use relative displacement from the current hip so the line
                # always starts ON the pedestrian.
                curr_hip = np.mean(t.current_keypoints[[11, 12], :2], axis=0)
                traj_pred = traj_pred - traj_pred[0] + curr_hip
                draw_pedestrian_prediction(
                    img=frame,
                    track_id=t.track_id,
                    bbox=t.bbox,
                    keypoints=t.current_keypoints,
                    intent_prob=intent_prob,
                    trajectory=traj_pred,
                )

            # Top HUD header
            cv2.putText(
                frame,
                f"PEDESTRIAN COLLISION PREDICTION SYSTEM | Frame {f+1}/{num_frames}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )

            if video_writer:
                video_writer.write(frame)

            if show_window:
                cv2.imshow("Pedestrian Prediction Demo", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    if video_writer:
        video_writer.release()
        print(f"[Demo] Synthetic demo successfully written to: {output_path}")

    if show_window:
        cv2.destroyAllWindows()


def _run_video_demo(
    video_source: str,
    model: torch.nn.Module,
    device: str,
    output_path: Optional[str],
    yolo_model_name: str,
    conf_thresh: float,
    show_window: bool,
) -> None:
    """Run demo with real video capture using YOLO-pose detector."""
    from ultralytics import YOLO

    detector = YOLO(yolo_model_name)
    src = int(video_source) if str(video_source).isdigit() else video_source
    cap = cv2.VideoCapture(src)
    # Higher inference resolution for distant pedestrians (small objects).
    # Measured on video_0046 (2070): detected frames 4/20@640, 5/20@960, 10/20@1280;
    # pure inference 13.6/15.4/18.5 ms. 1280 doubles usable range at 54 FPS.
    yolo_imgsz = 1280

    if not cap.isOpened():
        print(f"[Demo] Error: Cannot open video source {video_source}.")
        return

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    video_writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

    tracker = PedestrianTracker(iou_threshold=0.3, high_score_threshold=conf_thresh, window_size=20)

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = detector(frame, conf=conf_thresh, imgsz=yolo_imgsz, verbose=False)
            boxes, scores, keypoints = [], [], []

            if len(results) > 0 and results[0].keypoints is not None:
                r = results[0]
                boxes_data = r.boxes.xyxy.cpu().numpy()
                scores_data = r.boxes.conf.cpu().numpy()
                kpts_data = r.keypoints.data.cpu().numpy()

                # Ghost-detection gate: skip low-quality boxes with degenerate keypoints
                if len(boxes_data):
                    vis = kpts_data[:, :, 2].mean(axis=1)
                    spx = kpts_data[:, :, 0].max(axis=1) - kpts_data[:, :, 0].min(axis=1)
                    spy = kpts_data[:, :, 1].max(axis=1) - kpts_data[:, :, 1].min(axis=1)
                    good = (vis >= 0.30) & (spx > 5) & (spy > 5)
                    boxes_data, scores_data, kpts_data = boxes_data[good], scores_data[good], kpts_data[good]

                for b, s, k in zip(boxes_data, scores_data, kpts_data):
                    boxes.append(b)
                    scores.append(s)
                    k_norm = k.copy()
                    k_norm[:, 0] /= W
                    k_norm[:, 1] /= H
                    keypoints.append(k_norm)

            if len(boxes) > 0:
                active_tracks = tracker.update(np.array(boxes), np.array(scores), np.array(keypoints))
            else:
                active_tracks = tracker.update(np.empty((0, 4)), np.empty((0,)), np.empty((0, 17, 3)))

            for t in active_tracks:
                seq = t.get_pose_sequence()  # (3, 20, 17)
                tensor_in = torch.from_numpy(seq).unsqueeze(0).unsqueeze(-1).float().to(device)

                out = model(tensor_in)
                intent_prob = float(torch.softmax(out[:, :2], dim=-1)[0, 1].item())
                traj_pred = out[:, 2:].view(16, 2).detach().cpu().numpy()

                # Anchor trajectory to the person (relative displacement from current hip)
                curr_hip = np.mean(t.current_keypoints[[11, 12], :2], axis=0)
                traj_pred = traj_pred - traj_pred[0] + curr_hip
                draw_pedestrian_prediction(
                    img=frame,
                    track_id=t.track_id,
                    bbox=t.bbox,
                    keypoints=t.current_keypoints,
                    intent_prob=intent_prob,
                    trajectory=traj_pred,
                )

            if video_writer:
                video_writer.write(frame)

            if show_window:
                cv2.imshow("Pedestrian Prediction Demo", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    cap.release()
    if video_writer:
        video_writer.release()
        print(f"[Demo] Output video saved to: {output_path}")
    if show_window:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time Pedestrian Prediction Demo")
    parser.add_argument("--video", type=str, default=None, help="Video file or camera index.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path.")
    parser.add_argument("--output", type=str, default="output_demo.mp4", help="Output video path.")
    parser.add_argument("--yolo-model", type=str, default="yolo11n-pose.pt", help="YOLO-pose model.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu/cuda).")
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic simulation demo.")
    parser.add_argument("--frames", type=int, default=50, help="Number of frames in synthetic demo.")
    parser.add_argument("--show", action="store_true", help="Display GUI window.")
    args = parser.parse_args()

    run_demo(
        video_source=args.video,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        yolo_model_name=args.yolo_model,
        conf_thresh=args.conf,
        device=args.device,
        synthetic_mode=args.synthetic,
        num_synthetic_frames=args.frames,
        show_window=args.show,
    )


if __name__ == "__main__":
    main()
