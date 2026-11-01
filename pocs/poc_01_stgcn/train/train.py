"""Training script for ST-GCN multi-task pedestrian crossing intent and trajectory prediction."""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.pose_dataset import PoseDataset, create_synthetic_dataset
from models.head import MultiTaskLoss
from models.stgcn import STGCN
from utils.visualization import plot_training_curves


def compute_displacement_errors(pred: torch.Tensor, target: torch.Tensor) -> Tuple[float, float]:
    """Compute Average Displacement Error (ADE) and Final Displacement Error (FDE).

    Args:
        pred: (N, pred_len, 2)
        target: (N, pred_len, 2)

    Returns:
        ade: float mean distance across all future time steps
        fde: float mean distance at final time step
    """
    # Euclidean distance per point: (N, pred_len)
    dist = torch.norm(pred - target, p=2, dim=-1)
    ade = dist.mean().item()
    fde = dist[:, -1].mean().item()
    return ade, fde


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: MultiTaskLoss,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> Dict[str, float]:
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    total_intent_loss = 0.0
    total_traj_loss = 0.0
    correct_intent = 0
    total_samples = 0

    for poses, intents, trajs in loader:
        poses = poses.to(device)      # (N, C, T, V, M)
        intents = intents.to(device)  # (N,)
        trajs = trajs.to(device)      # (N, pred_len, 2)
        N = poses.size(0)

        optimizer.zero_grad()
        out = model(poses)  # (N, 34)

        intent_logits = out[:, :2]
        traj_preds = out[:, 2:].view(N, 16, 2)

        loss, metrics = criterion(intent_logits, traj_preds, intents, trajs)
        loss.backward()

        # Gradient clipping for stable training
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss += loss.item() * N
        total_intent_loss += metrics["loss_intent"].item() * N
        total_traj_loss += metrics["loss_traj"].item() * N

        preds = torch.argmax(intent_logits, dim=-1)
        correct_intent += (preds == intents).sum().item()
        total_samples += N

    return {
        "loss": total_loss / max(1, total_samples),
        "loss_intent": total_intent_loss / max(1, total_samples),
        "loss_traj": total_traj_loss / max(1, total_samples),
        "accuracy": correct_intent / max(1, total_samples),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: MultiTaskLoss,
    device: str,
) -> Dict[str, float]:
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0.0
    total_intent_loss = 0.0
    total_traj_loss = 0.0
    correct_intent = 0
    total_samples = 0
    all_ades: List[float] = []
    all_fdes: List[float] = []

    with torch.no_grad():
        for poses, intents, trajs in loader:
            poses = poses.to(device)
            intents = intents.to(device)
            trajs = trajs.to(device)
            N = poses.size(0)

            out = model(poses)
            intent_logits = out[:, :2]
            traj_preds = out[:, 2:].view(N, 16, 2)

            loss, metrics = criterion(intent_logits, traj_preds, intents, trajs)

            total_loss += loss.item() * N
            total_intent_loss += metrics["loss_intent"].item() * N
            total_traj_loss += metrics["loss_traj"].item() * N

            preds = torch.argmax(intent_logits, dim=-1)
            correct_intent += (preds == intents).sum().item()
            total_samples += N

            ade, fde = compute_displacement_errors(traj_preds, trajs)
            all_ades.append(ade)
            all_fdes.append(fde)

    return {
        "loss": total_loss / max(1, total_samples),
        "loss_intent": total_intent_loss / max(1, total_samples),
        "loss_traj": total_traj_loss / max(1, total_samples),
        "accuracy": correct_intent / max(1, total_samples),
        "ade": float(np.mean(all_ades)) if all_ades else 0.0,
        "fde": float(np.mean(all_fdes)) if all_fdes else 0.0,
    }


def train(
    config_path: str = "./configs/default.yaml",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    lambda_traj: Optional[float] = None,
    device_name: Optional[str] = None,
    save_dir: Optional[str] = None,
) -> str:
    """Main training routine."""
    # Load configuration
    cfg = {}
    if Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    # Resolve overrides
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    data_cfg = cfg.get("data", {})

    num_epochs = epochs or train_cfg.get("epochs", 40)
    batch_sz = batch_size or train_cfg.get("batch_size", 32)
    learning_rate = lr or train_cfg.get("learning_rate", 0.001)
    weight_decay = train_cfg.get("weight_decay", 1e-4)
    lambda_t = lambda_traj if lambda_traj is not None else train_cfg.get("lambda_traj", 1.5)
    device = device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(save_dir or train_cfg.get("save_dir", "./checkpoints"))
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] Initializing training on {device} (Epochs: {num_epochs}, Batch: {batch_sz}, LR: {learning_rate})...")

    # Prepare datasets
    train_path = Path(data_cfg.get("train_path", "./data/train_poses.npz"))
    val_path = Path(data_cfg.get("val_path", "./data/val_poses.npz"))

    if not train_path.exists():
        print(f"[Train] Generating default dataset at {train_path} and {val_path}...")
        create_synthetic_dataset(train_path, num_samples=160)
        create_synthetic_dataset(val_path, num_samples=40)

    train_dataset = PoseDataset(train_path, augment=True)
    val_dataset = PoseDataset(val_path, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_sz, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_sz, shuffle=False)

    # Initialize model
    model = STGCN(
        in_channels=model_cfg.get("in_channels", 3),
        num_joints=model_cfg.get("num_joints", 17),
        window_size=model_cfg.get("window_size", 20),
        pred_len=model_cfg.get("pred_len", 16),
        num_classes=model_cfg.get("num_classes", 2),
        channels=model_cfg.get("channels", [64, 64, 64, 128, 128, 256]),
        dropout=model_cfg.get("dropout", 0.1),
    ).to(device)

    criterion = MultiTaskLoss(lambda_traj=lambda_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_ade": [],
        "val_fde": [],
    }

    best_val_loss = float("inf")
    best_checkpoint_path = out_dir / "best_model.pth"

    for epoch in range(1, num_epochs + 1):
        train_res = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_res = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_res["loss"])
        history["val_loss"].append(val_res["loss"])
        history["val_acc"].append(val_res["accuracy"])
        history["val_ade"].append(val_res["ade"])
        history["val_fde"].append(val_res["fde"])

        print(
            f"Epoch {epoch:02d}/{num_epochs:02d} | "
            f"Train Loss: {train_res['loss']:.4f} (Acc: {train_res['accuracy']:.1%}) | "
            f"Val Loss: {val_res['loss']:.4f} (Acc: {val_res['accuracy']:.1%}, ADE: {val_res['ade']:.4f}, FDE: {val_res['fde']:.4f})"
        )

        # Save best model
        if val_res["loss"] < best_val_loss:
            best_val_loss = val_res["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_res["loss"],
                    "val_acc": val_res["accuracy"],
                    "val_ade": val_res["ade"],
                    "val_fde": val_res["fde"],
                    "config": cfg,
                },
                best_checkpoint_path,
            )

    # Save last model
    last_checkpoint_path = out_dir / "last_model.pth"
    torch.save({"epoch": num_epochs, "model_state_dict": model.state_dict()}, last_checkpoint_path)

    # Plot training curves
    plot_training_curves(history, out_dir / "training_curves.png")
    print(f"[Train] Training complete. Best model saved to: {best_checkpoint_path}")
    return str(best_checkpoint_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ST-GCN for Pedestrian Intent and Trajectory Prediction")
    parser.add_argument("--config", type=str, default="./configs/default.yaml", help="Path to config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--lambda-traj", type=float, default=None, help="Trajectory loss weight.")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu/cuda).")
    parser.add_argument("--save-dir", type=str, default=None, help="Checkpoint directory.")
    args = parser.parse_args()

    train(
        config_path=args.config,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lambda_traj=args.lambda_traj,
        device_name=args.device,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    main()
