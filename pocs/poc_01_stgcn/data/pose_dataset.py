"""Dataset class for pedestrian skeleton sequences and synthetic data generation."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset


# Left and right keypoint index pairs in COCO-17 for horizontal flipping
COCO_LR_PAIRS = [
    (1, 2),    # eyes
    (3, 4),    # ears
    (5, 6),    # shoulders
    (7, 8),    # elbows
    (9, 10),   # wrists
    (11, 12),  # hips
    (13, 14),  # knees
    (15, 16),  # ankles
]


def generate_synthetic_sample(
    window_size: int = 20,
    pred_len: int = 16,
    is_crossing: Optional[bool] = None,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """Generate a single realistic pedestrian skeleton sequence with temporal dynamics.

    Returns:
        pose_seq: (C=3, T=20, V=17, M=1) normalized coordinates + confidence
        intent: int (0: not crossing, 1: crossing)
        future_traj: (pred_len=16, 2) future hip coordinates
    """
    if is_crossing is None:
        is_crossing = bool(np.random.rand() > 0.5)

    intent = 1 if is_crossing else 0
    total_frames = window_size + pred_len

    # Starting position in normalized frame coordinates [0, 1]
    start_x = np.random.uniform(0.2, 0.8)
    start_y = np.random.uniform(0.4, 0.6)
    scale = np.random.uniform(0.25, 0.4)  # Height of pedestrian in normalized coordinates

    # Velocity: crossing pedestrians have noticeable horizontal velocity dx
    if is_crossing:
        direction = 1.0 if np.random.rand() > 0.5 else -1.0
        vx = direction * np.random.uniform(0.005, 0.012)
        vy = np.random.uniform(-0.001, 0.003)
    else:
        # Non-crossing pedestrians linger or walk parallel to vehicle path (vertical or small dx)
        vx = np.random.uniform(-0.001, 0.001)
        vy = np.random.uniform(0.001, 0.005)

    # Standard relative COCO-17 template offsets centered at pelvis/hip
    template = np.array(
        [
            [0.0, -0.45],    # 0: nose
            [-0.03, -0.47],  # 1: left eye
            [0.03, -0.47],   # 2: right eye
            [-0.06, -0.46],  # 3: left ear
            [0.06, -0.46],   # 4: right ear
            [-0.10, -0.35],  # 5: left shoulder
            [0.10, -0.35],   # 6: right shoulder
            [-0.14, -0.20],  # 7: left elbow
            [0.14, -0.20],   # 8: right elbow
            [-0.16, -0.05],  # 9: left wrist
            [0.16, -0.05],   # 10: right wrist
            [-0.07, 0.0],    # 11: left hip
            [0.07, 0.0],     # 12: right hip
            [-0.08, 0.22],   # 13: left knee
            [0.08, 0.22],    # 14: right knee
            [-0.09, 0.45],   # 15: left ankle
            [0.09, 0.45],    # 16: right ankle
        ],
        dtype=np.float32,
    ) * scale

    full_poses = []
    hip_trajectories = []

    for t in range(total_frames):
        # Current center coordinates with small walking sway
        hip_x = start_x + vx * t + 0.003 * np.sin(0.4 * t)
        hip_y = start_y + vy * t + 0.002 * np.cos(0.4 * t)
        hip_trajectories.append([hip_x, hip_y])

        # Gait simulation: legs and arms oscillate periodically
        gait_phase = 0.5 * t
        frame_joints = template.copy()

        # Leg swing
        frame_joints[13, 0] += 0.02 * np.sin(gait_phase)
        frame_joints[14, 0] -= 0.02 * np.sin(gait_phase)
        frame_joints[15, 0] += 0.04 * np.sin(gait_phase)
        frame_joints[16, 0] -= 0.04 * np.sin(gait_phase)

        # Arm swing
        frame_joints[7, 0] -= 0.03 * np.sin(gait_phase)
        frame_joints[8, 0] += 0.03 * np.sin(gait_phase)
        frame_joints[9, 0] -= 0.05 * np.sin(gait_phase)
        frame_joints[10, 0] += 0.05 * np.sin(gait_phase)

        # Place joints at absolute coordinates
        frame_joints[:, 0] += hip_x
        frame_joints[:, 1] += hip_y

        # Confidence scores close to 1.0 with minor variance
        confs = np.random.uniform(0.85, 0.99, size=(17, 1))

        # (17, 3) where columns are x, y, conf
        pose_t = np.hstack([frame_joints, confs])
        full_poses.append(pose_t)

    # Observation window: first window_size frames
    obs_poses = np.stack(full_poses[:window_size], axis=0)  # (T=20, V=17, C=3)
    # Shape (C=3, T=20, V=17, M=1)
    obs_poses = np.transpose(obs_poses, (2, 0, 1))[:, :, :, np.newaxis].astype(np.float32)

    # Future trajectory: hip points from window_size to window_size + pred_len
    future_traj = np.array(hip_trajectories[window_size : window_size + pred_len], dtype=np.float32)

    return obs_poses, intent, future_traj


def create_synthetic_dataset(output_path: Union[str, Path], num_samples: int = 120) -> None:
    """Generate and save a synthetic dataset to an .npz file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    poses_list, intent_list, traj_list = [], [], []
    for _ in range(num_samples):
        p, i, t = generate_synthetic_sample()
        poses_list.append(p)
        intent_list.append(i)
        traj_list.append(t)

    np.savez_compressed(
        output_path,
        poses=np.stack(poses_list, axis=0),        # (N, 3, T, 17, 1)
        intents=np.array(intent_list, dtype=np.int64), # (N,)
        trajectories=np.stack(traj_list, axis=0),  # (N, pred_len, 2)
    )


class PoseDataset(Dataset):
    """PyTorch Dataset for pedestrian skeleton sequences, crossing intent labels,

    and future trajectory coordinates.
    """

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        augment: bool = False,
        synthetic_fallback: bool = True,
        num_synthetic_samples: int = 100,
    ) -> None:
        self.augment = augment
        self.poses: np.ndarray = np.empty(0)
        self.intents: np.ndarray = np.empty(0)
        self.trajectories: np.ndarray = np.empty(0)

        loaded = False
        if data_path is not None and Path(data_path).exists():
            try:
                data = np.load(data_path)
                self.poses = data["poses"].astype(np.float32)
                self.intents = data["intents"].astype(np.int64)
                self.trajectories = data["trajectories"].astype(np.float32)
                loaded = True
            except Exception as e:
                print(f"[PoseDataset] Warning: Failed to load {data_path} ({e}).")

        if not loaded:
            if synthetic_fallback:
                print(f"[PoseDataset] Generating {num_synthetic_samples} synthetic samples in memory.")
                p_list, i_list, t_list = [], [], []
                for _ in range(num_synthetic_samples):
                    p, i, t = generate_synthetic_sample()
                    p_list.append(p)
                    i_list.append(i)
                    t_list.append(t)
                self.poses = np.stack(p_list, axis=0).astype(np.float32)
                self.intents = np.array(i_list, dtype=np.int64)
                self.trajectories = np.stack(t_list, axis=0).astype(np.float32)
            else:
                raise FileNotFoundError(f"Dataset path {data_path} not found and synthetic_fallback is False.")

    def __len__(self) -> int:
        return len(self.intents)

    def _apply_augmentation(
        self,
        pose: np.ndarray,
        intent: int,
        traj: np.ndarray,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Apply data augmentation: horizontal flipping, spatial jitter, and temporal jitter."""
        pose = pose.copy()
        traj = traj.copy()

        # 1. Random horizontal flip (50% probability)
        if np.random.rand() > 0.5:
            # Flip x-coordinates in pose (C=0 is x, C=1 is y, C=2 is conf)
            pose[0, :, :, :] = 1.0 - pose[0, :, :, :]
            # Flip left-right keypoint pairs in COCO
            for left, right in COCO_LR_PAIRS:
                tmp = pose[:, :, left, :].copy()
                pose[:, :, left, :] = pose[:, :, right, :]
                pose[:, :, right, :] = tmp
            # Flip x-coordinates in trajectory
            traj[:, 0] = 1.0 - traj[:, 0]

        # 2. Random Gaussian noise jittering
        if np.random.rand() > 0.5:
            noise = np.random.normal(0.0, 0.005, size=pose[:2].shape).astype(np.float32)
            pose[:2] = np.clip(pose[:2] + noise, 0.0, 1.0)

        # 3. Random scale / translation jittering
        if np.random.rand() > 0.5:
            scale_factor = np.random.uniform(0.95, 1.05)
            shift_x = np.random.uniform(-0.02, 0.02)
            shift_y = np.random.uniform(-0.02, 0.02)

            pose[0] = np.clip((pose[0] - 0.5) * scale_factor + 0.5 + shift_x, 0.0, 1.0)
            pose[1] = np.clip((pose[1] - 0.5) * scale_factor + 0.5 + shift_y, 0.0, 1.0)
            traj[:, 0] = np.clip((traj[:, 0] - 0.5) * scale_factor + 0.5 + shift_x, 0.0, 1.0)
            traj[:, 1] = np.clip((traj[:, 1] - 0.5) * scale_factor + 0.5 + shift_y, 0.0, 1.0)

        return pose, intent, traj

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:

        pose: Tensor of shape (C=3, T=20, V=17, M=1) or (C, T, V, M)
        intent: Tensor scalar (0 or 1)
        traj: Tensor of shape (pred_len=16, 2)
        """
        pose = self.poses[idx]
        intent = self.intents[idx]
        traj = self.trajectories[idx]

        if self.augment:
            pose, intent, traj = self._apply_augmentation(pose, intent, traj)

        return (
            torch.from_numpy(pose).float(),
            torch.tensor(intent, dtype=torch.long),
            torch.from_numpy(traj).float(),
        )
