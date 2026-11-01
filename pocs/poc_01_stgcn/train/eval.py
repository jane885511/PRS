"""Evaluation script for ST-GCN pedestrian crossing intent and trajectory prediction."""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, Optional
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.pose_dataset import PoseDataset, create_synthetic_dataset
from models.stgcn import STGCN


def evaluate_model(
    checkpoint_path: Optional[str] = None,
    data_path: str = "./data/val_poses.npz",
    device: str = "cpu",
    output_json: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate model on dataset and report AUC, Accuracy, F1, ADE, and FDE."""
    # Ensure dataset exists
    if not Path(data_path).exists():
        print(f"[Eval] Data file {data_path} not found. Generating evaluation dataset...")
        create_synthetic_dataset(data_path, num_samples=80)

    dataset = PoseDataset(data_path, augment=False)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # Initialize model
    model = STGCN(
        in_channels=3,
        num_joints=17,
        window_size=20,
        pred_len=16,
        num_classes=2,
    ).to(device)

    if checkpoint_path and Path(checkpoint_path).exists():
        print(f"[Eval] Loading weights from {checkpoint_path}...")
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
    else:
        print("[Eval] Notice: Evaluating with initialized ST-GCN model.")

    model.eval()

    all_preds = []
    all_probs = []
    all_targets = []
    all_traj_preds = []
    all_traj_targets = []

    with torch.no_grad():
        for poses, intents, trajs in loader:
            poses = poses.to(device)
            N = poses.size(0)

            out = model(poses)
            intent_logits = out[:, :2]
            traj_preds = out[:, 2:].view(N, 16, 2)

            probs = torch.softmax(intent_logits, dim=-1)[:, 1].cpu().numpy()
            preds = torch.argmax(intent_logits, dim=-1).cpu().numpy()

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_targets.extend(intents.numpy().tolist())

            all_traj_preds.append(traj_preds.cpu().numpy())
            all_traj_targets.append(trajs.numpy())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    traj_preds = np.concatenate(all_traj_preds, axis=0)      # (N, 16, 2)
    traj_targets = np.concatenate(all_traj_targets, axis=0)  # (N, 16, 2)

    # 1. Intent Classification Metrics
    accuracy = float(accuracy_score(all_targets, all_preds))

    # ROC-AUC calculation (guard against single-class batch)
    if len(np.unique(all_targets)) > 1:
        auc = float(roc_auc_score(all_targets, all_probs))
    else:
        auc = 0.5

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="binary", zero_division=0
    )

    # 2. Trajectory Prediction Metrics (ADE / FDE)
    # Euclidean distance per waypoint: (N, 16)
    dist = np.linalg.norm(traj_preds - traj_targets, axis=-1)
    ade = float(np.mean(dist))
    fde = float(np.mean(dist[:, -1]))

    # Step-wise errors (steps 4, 8, 12, 16)
    step_errors = {
        f"de_step_{s+1}": float(np.mean(dist[:, s]))
        for s in [3, 7, 11, 15] if s < dist.shape[1]
    }

    results = {
        "intent_auc": auc,
        "intent_accuracy": accuracy,
        "intent_precision": float(precision),
        "intent_recall": float(recall),
        "intent_f1": float(f1),
        "traj_ade": ade,
        "traj_fde": fde,
        **step_errors,
    }

    # Print Formatted Evaluation Report
    print("\n" + "=" * 55)
    print("       PEDESTRIAN PREDICTION EVALUATION REPORT       ")
    print("=" * 55)
    print(" [Intent Classification]")
    print(f"  * ROC-AUC:          {auc:.4f}")
    print(f"  * Accuracy:         {accuracy:.2%}")
    print(f"  * Precision:        {precision:.4f}")
    print(f"  * Recall:           {recall:.4f}")
    print(f"  * F1-Score:         {f1:.4f}")
    print("-" * 55)
    print(" [Trajectory Forecasting (Normalized)]")
    print(f"  * ADE (Avg Error):  {ade:.4f}")
    print(f"  * FDE (Final Error):{fde:.4f}")
    for k, v in step_errors.items():
        print(f"  * {k:18s}: {v:.4f}")
    print("=" * 55 + "\n")

    if output_json:
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[Eval] Metrics written to {output_json}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ST-GCN on Pedestrian Intent & Trajectory")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth", help="Checkpoint path.")
    parser.add_argument("--data-path", type=str, default="./data/val_poses.npz", help="Test/val data path.")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu/cuda).")
    parser.add_argument("--output-json", type=str, default=None, help="Save metrics to JSON.")
    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        device=args.device,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
