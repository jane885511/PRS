"""Prediction heads for pedestrian crossing intent classification and future trajectory regression."""

from typing import Dict, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class IntentClassificationHead(nn.Module):
    """Classification head for pedestrian crossing intent (e.g., cross vs. not cross)."""

    def __init__(
        self,
        in_features: int = 256,
        num_classes: int = 2,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

        x: Feature tensor of shape (N, in_features).

        Returns:
            Logits of shape (N, num_classes).
        """
        return self.net(x)


class TrajectoryRegressionHead(nn.Module):
    """Regression head for pedestrian hip future trajectory coordinates (T_f frames, 2D (x, y))."""

    def __init__(
        self,
        in_features: int = 256,
        pred_len: int = 16,
        coord_dim: int = 2,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.coord_dim = coord_dim
        out_features = pred_len * coord_dim

        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

        x: Feature tensor of shape (N, in_features).

        Returns:
            Predicted future trajectory of shape (N, pred_len, coord_dim).
        """
        out = self.net(x)
        return out.view(-1, self.pred_len, self.coord_dim)


class PedestrianPredictionHead(nn.Module):
    """Multi-task prediction head combining crossing intent classification

    and future trajectory regression.
    """

    def __init__(
        self,
        in_features: int = 256,
        num_classes: int = 2,
        pred_len: int = 16,
        coord_dim: int = 2,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.pred_len = pred_len
        self.coord_dim = coord_dim

        self.intent_head = IntentClassificationHead(
            in_features=in_features,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.traj_head = TrajectoryRegressionHead(
            in_features=in_features,
            pred_len=pred_len,
            coord_dim=coord_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = False,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]:
        """Args:

        x: Feature tensor of shape (N, in_features). return_dict: If True,
        returns dict, else tuple (intent_logits, traj).

        Returns:
            intent_logits: (N, num_classes)
            traj: (N, pred_len, coord_dim)
        """
        intent_logits = self.intent_head(x)
        traj = self.traj_head(x)

        if return_dict:
            return {"intent": intent_logits, "traj": traj}
        return intent_logits, traj


class MultiTaskLoss(nn.Module):
    """Multi-task loss function combining BCE with logits (intent) and MSE (trajectory).

    Loss = BCE(intent) + lambda_traj * MSE(traj)
    """

    def __init__(self, lambda_traj: float = 1.0, class_weights: torch.Tensor = None) -> None:
        super().__init__()
        self.lambda_traj = lambda_traj
        if class_weights is not None:
            self.intent_criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.intent_criterion = nn.CrossEntropyLoss()
        self.traj_criterion = nn.MSELoss()

    def forward(
        self,
        intent_preds: torch.Tensor,
        traj_preds: torch.Tensor,
        intent_targets: torch.Tensor,
        traj_targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute the weighted multi-task loss.

        Args:
            intent_preds: (N, num_classes) logits
            traj_preds: (N, pred_len, 2) predicted coordinates
            intent_targets: (N,) ground-truth class labels (0 or 1)
            traj_targets: (N, pred_len, 2) ground-truth future coordinates

        Returns:
            total_loss: scalar tensor
            metrics: dict of individual loss values
        """
        # Intent classification loss
        loss_intent = self.intent_criterion(intent_preds, intent_targets.long())

        # Trajectory regression loss
        loss_traj = self.traj_criterion(traj_preds, traj_targets.float())

        total_loss = loss_intent + self.lambda_traj * loss_traj

        metrics = {
            "loss_total": total_loss.detach(),
            "loss_intent": loss_intent.detach(),
            "loss_traj": loss_traj.detach(),
        }
        return total_loss, metrics
