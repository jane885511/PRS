"""Visualization utilities for skeleton rendering, trajectory projection, and alert badges."""

from typing import Dict, List, Optional, Tuple, Union
import cv2
import matplotlib.pyplot as plt
import numpy as np


# Limb connections in COCO-17
LIMBS = [
    # Head / Face
    (0, 1), (0, 2), (1, 3), (2, 4),
    # Torso
    (0, 5), (0, 6), (5, 6), (5, 11), (6, 12), (11, 12),
    # Left Arm
    (5, 7), (7, 9),
    # Right Arm
    (6, 8), (8, 10),
    # Left Leg
    (11, 13), (13, 15),
    # Right Leg
    (12, 14), (14, 16),
]

# Color palette (BGR format for OpenCV)
COLOR_LEFT = (255, 128, 0)     # Sky Blue / Cyan
COLOR_RIGHT = (0, 165, 255)    # Orange
COLOR_CENTER = (0, 255, 255)   # Yellow
COLOR_SAFE = (0, 200, 0)       # Green
COLOR_CAUTION = (0, 215, 255)  # Amber / Yellow
COLOR_ALERT = (0, 0, 255)      # Red
COLOR_NEUTRAL = (255, 255, 255)  # White — neutral overlay when risk colors disabled


def get_limb_color(j1: int, j2: int) -> Tuple[int, int, int]:
    """Return distinct color based on limb side."""
    # Left side joint indices: 1, 3, 5, 7, 9, 11, 13, 15 (odd numbers except 0)
    # Right side joint indices: 2, 4, 6, 8, 10, 12, 14, 16 (even numbers except 0)
    if j1 in (5, 7, 9, 11, 13, 15) and j2 in (5, 7, 9, 11, 13, 15):
        return COLOR_LEFT
    elif j1 in (6, 8, 10, 12, 14, 16) and j2 in (6, 8, 10, 12, 14, 16):
        return COLOR_RIGHT
    else:
        return COLOR_CENTER


def draw_skeleton(
    img: np.ndarray,
    keypoints: np.ndarray,
    conf_thresh: float = 0.3,
    joint_radius: int = 3,
    bone_thickness: int = 2,
) -> np.ndarray:
    """Draw COCO-17 skeleton joints and bones onto an image frame.

    Args:
        img: BGR image (H, W, 3).
        keypoints: Array of shape (17, 3) where columns are (x, y, conf),
                   or (17, 2) in absolute pixel coordinates.
        conf_thresh: Minimum confidence to render.
        joint_radius: Radius of joint circles.
        bone_thickness: Line thickness for bones.

    Returns:
        Annotated BGR image.
    """
    H, W = img.shape[:2]
    kpts = np.array(keypoints, dtype=np.float32)

    # Scale normalized coordinates to absolute pixels if values are in [0, 1]
    if np.max(kpts[:, :2]) <= 1.0:
        kpts[:, 0] *= W
        kpts[:, 1] *= H

    # Draw limb bones
    for j1, j2 in LIMBS:
        conf1 = kpts[j1, 2] if kpts.shape[1] > 2 else 1.0
        conf2 = kpts[j2, 2] if kpts.shape[1] > 2 else 1.0

        if conf1 >= conf_thresh and conf2 >= conf_thresh:
            pt1 = (int(round(kpts[j1, 0])), int(round(kpts[j1, 1])))
            pt2 = (int(round(kpts[j2, 0])), int(round(kpts[j2, 1])))
            color = get_limb_color(j1, j2)
            cv2.line(img, pt1, pt2, color, thickness=bone_thickness, lineType=cv2.LINE_AA)

    # Draw joint dots
    for idx in range(len(kpts)):
        conf = kpts[idx, 2] if kpts.shape[1] > 2 else 1.0
        if conf >= conf_thresh:
            center = (int(round(kpts[idx, 0])), int(round(kpts[idx, 1])))
            cv2.circle(img, center, joint_radius, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(img, center, joint_radius, (0, 0, 0), 1, lineType=cv2.LINE_AA)

    return img


def draw_trajectory(
    img: np.ndarray,
    trajectory: np.ndarray,
    color: Tuple[int, int, int] = COLOR_ALERT,
    thickness: int = 2,
    draw_dots: bool = True,
    normalized: bool = True,
) -> np.ndarray:
    """Draw predicted future trajectory path with gradient points.

    Args:
        img: BGR image (H, W, 3).
        trajectory: Array of shape (T_f, 2) normalized or pixel coordinates.
        color: Primary trajectory BGR color.
        thickness: Line thickness.
        draw_dots: Whether to draw points at waypoints.

    Returns:
        Annotated BGR image.
    """
    H, W = img.shape[:2]
    if trajectory is None or len(np.atleast_1d(np.asarray(trajectory))) == 0:
        return img
    traj = np.asarray(trajectory, dtype=np.float32).reshape(-1, 2)

    # Model outputs normalized coords that may slightly exceed 1.0 near frame edges —
    # trust the explicit `normalized` flag instead of a fragile max<=1.0 heuristic.
    if normalized:
        pts = np.zeros_like(traj)
        pts[:, 0] = traj[:, 0] * W
        pts[:, 1] = traj[:, 1] * H
    else:
        pts = traj.copy()

    num_pts = len(pts)
    outline = (0, 0, 0)  # black outline for contrast on bright backgrounds
    for i in range(num_pts - 1):
        pt1 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
        pt2 = (int(round(pts[i + 1, 0])), int(round(pts[i + 1, 1])))

        # Black outline pass, then main color pass (描外緣黑邊)
        cv2.line(img, pt1, pt2, outline, thickness + 2, lineType=cv2.LINE_AA)
        cv2.line(img, pt1, pt2, color, thickness, lineType=cv2.LINE_AA)

        if draw_dots:
            alpha = (i + 1) / num_pts
            radius = max(2, int(round(2 + 2 * alpha)))
            cv2.circle(img, pt1, radius + 1, outline, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, pt1, radius, color, -1, lineType=cv2.LINE_AA)

    # End point marker
    if num_pts > 0:
        end_pt = (int(round(pts[-1, 0])), int(round(pts[-1, 1])))
        cv2.circle(img, end_pt, 6, outline, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, end_pt, 5, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, end_pt, 7, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    return img


def draw_pedestrian_prediction(
    img: np.ndarray,
    track_id: int,
    bbox: np.ndarray,
    keypoints: np.ndarray,
    intent_prob: float,
    trajectory: np.ndarray,
    caution_thresh: float = 0.35,
    alert_thresh: float = 0.70,
    show_risk_color: bool = False,
) -> np.ndarray:
    """Render full pedestrian visual overlay: bounding box, skeleton, trajectory,

    and warning badge.

    show_risk_color=False (default): neutral white/cyan styling — no red/amber/green
    risk coloring on bbox, trajectory, or badge. Risk coloring can be re-enabled
    with show_risk_color=True (kept for later integration stages).
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)

    # Risk category & color (only used when show_risk_color=True)
    if intent_prob >= alert_thresh:
        risk_label = "HIGH ALERT"
        risk_color = COLOR_ALERT
    elif intent_prob >= caution_thresh:
        risk_label = "CAUTION"
        risk_color = COLOR_CAUTION
    else:
        risk_label = "SAFE"
        risk_color = COLOR_SAFE

    # Neutral styling when risk colors are off
    color = risk_color if show_risk_color else COLOR_NEUTRAL
    badge_text = f"ID:{track_id} | p(cross) {intent_prob:.0%}"

    # 1. Draw Bounding Box with rounded corners aesthetic
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

    # 2. Draw Skeleton
    draw_skeleton(img, keypoints)

    # 3. Draw Future Trajectory (model output is normalized coords)
    draw_trajectory(img, trajectory, color=color, thickness=2, normalized=True)

    # 4. Draw Header Badge
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(badge_text, font, font_scale, font_thickness)

    badge_y1 = max(0, y1 - text_h - 8)
    badge_y2 = y1
    badge_x2 = min(W, x1 + text_w + 10)

    # Semi-transparent background for text
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # White text
    cv2.putText(
        img,
        badge_text,
        (x1 + 5, y1 - 4),
        font,
        font_scale,
        (255, 255, 255),
        font_thickness,
        lineType=cv2.LINE_AA,
    )

    return img


def plot_training_curves(history: Dict[str, List[float]], save_path: Union[str, np.ndarray]) -> None:
    """Plot multi-task training loss, accuracy, and ADE/FDE curves."""
    epochs = range(1, len(history.get("train_loss", [])) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. Loss curves
    axes[0].plot(epochs, history.get("train_loss", []), label="Train Loss", color="royalblue")
    if "val_loss" in history:
        axes[0].plot(epochs, history["val_loss"], label="Val Loss", color="crimson", linestyle="--")
    axes[0].set_title("Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Intent Accuracy / AUC
    if "val_acc" in history:
        axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", color="forestgreen")
    if "val_auc" in history:
        axes[1].plot(epochs, history["val_auc"], label="Val AUC", color="darkorange", linestyle="--")
    axes[1].set_title("Crossing Intent Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Trajectory ADE / FDE
    if "val_ade" in history:
        axes[2].plot(epochs, history["val_ade"], label="Val ADE", color="purple")
    if "val_fde" in history:
        axes[2].plot(epochs, history["val_fde"], label="Val FDE", color="red", linestyle="--")
    axes[2].set_title("Trajectory Error (ADE / FDE)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Normalized Error")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
