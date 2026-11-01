"""Spatial-Temporal Graph Convolutional Network (ST-GCN) for Pedestrian Action and Trajectory Prediction.

Implements:
1. COCO-17 keypoints skeleton graph with shortest-path distance calculation.
2. Distance-based graph partitioning (k=1: center/self-loop, k=2: 1-hop neighbor, k>=3: distant).
3. Spatial graph convolution with learnable edge importance weighting.
4. Temporal 1D convolution with kernel size 9.
5. Multi-task prediction head for crossing intent and future hip trajectory regression.
"""

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.head import PedestrianPredictionHead


# COCO 17 Keypoints Definition
# 0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear
# 5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow
# 9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip
# 13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
COCO_17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),      # Face
    (0, 5), (0, 6), (5, 6),              # Head to shoulders & chest
    (5, 7), (7, 9),                      # Left arm
    (6, 8), (8, 10),                     # Right arm
    (5, 11), (6, 12),                    # Torso sides
    (11, 12),                            # Pelvis / Hips
    (11, 13), (13, 15),                  # Left leg
    (12, 14), (14, 16),                  # Right leg
]


class COCOGraph:
    """Graph representation for COCO-17 human skeleton.

    Generates the adjacency matrix and distance-based partitioning matrix:
    - Partition 0 (k=1): Root node / self-loops (distance == 0)
    - Partition 1 (k=2): Direct / 1-hop neighbor nodes (distance == 1)
    - Partition 2 (k>=3): Distant neighbor nodes (distance >= 2)
    """

    def __init__(
        self,
        num_nodes: int = 17,
        edges: Optional[List[Tuple[int, int]]] = None,
        strategy: str = "distance",
        max_hop: int = 2,
    ) -> None:
        self.num_nodes = num_nodes
        self.edges = edges if edges is not None else COCO_17_EDGES
        self.strategy = strategy
        self.max_hop = max_hop
        self.A = self._build_graph()

    def _build_graph(self) -> np.ndarray:
        """Compute shortest path distances and build partition matrices."""
        # 1. Initialize distance matrix
        dist = np.full((self.num_nodes, self.num_nodes), np.inf, dtype=np.float32)
        np.fill_diagonal(dist, 0.0)

        # 2. Add skeleton edges (undirected)
        for i, j in self.edges:
            dist[i, j] = 1.0
            dist[j, i] = 1.0

        # 3. Floyd-Warshall algorithm for shortest path distances
        for k in range(self.num_nodes):
            for i in range(self.num_nodes):
                for j in range(self.num_nodes):
                    if dist[i, k] + dist[k, j] < dist[i, j]:
                        dist[i, j] = dist[i, k] + dist[k, j]

        self.dist_matrix = dist

        # 4. Partitioning strategy
        if self.strategy == "distance":
            # 3 partitions:
            # k=0: self / center (d == 0)
            # k=1: 1-hop neighbor (d == 1)
            # k=2: 2-hop or higher distant neighbor (d >= 2 and d < inf)
            K = 3
            A = np.zeros((K, self.num_nodes, self.num_nodes), dtype=np.float32)
            A[0] = (dist == 0).astype(np.float32)
            A[1] = (dist == 1).astype(np.float32)
            A[2] = ((dist >= 2) & (dist < np.inf)).astype(np.float32)

            # Row-normalize each partition matrix: D^-1 * A
            for k_idx in range(K):
                deg = np.sum(A[k_idx], axis=1)
                deg_inv = np.zeros_like(deg)
                valid = deg > 0
                deg_inv[valid] = 1.0 / deg[valid]
                A[k_idx] = np.dot(np.diag(deg_inv), A[k_idx])
            return A
        else:
            # Fallback uniform adjacency with self-loops
            A_base = (dist <= 1).astype(np.float32)
            deg = np.sum(A_base, axis=1)
            deg_inv = 1.0 / np.maximum(deg, 1e-6)
            A_norm = np.dot(np.diag(deg_inv), A_base)
            return A_norm[np.newaxis, :, :]


class SpatialGraphConv(nn.Module):
    """Spatial Graph Convolution Layer with learnable edge importance weights.

    Performs graph convolution over partitions:
    X_out = sum_{k=0}^{K-1} (A_k * M_k) * X * W_k
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
    ) -> None:
        super().__init__()
        self.num_partitions, self.num_nodes, _ = A.shape
        self.out_channels = out_channels

        # Register normalized adjacency buffer
        self.register_buffer("A", A.clone().detach().float())

        # Learnable edge importance mask M of shape (K, V, V)
        self.edge_importance = nn.Parameter(torch.ones(self.num_partitions, self.num_nodes, self.num_nodes))

        # 1x1 Conv projecting input channels to K * out_channels
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * self.num_partitions,
            kernel_size=1,
            bias=True,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

        x: (N, C_in, T, V)

        Returns:
            (N, C_out, T, V)
        """
        N, C, T, V = x.size()

        # 1x1 conv to get partition features: (N, K * C_out, T, V)
        x_conv = self.conv(x)
        # Reshape to (N, K, C_out, T, V)
        x_conv = x_conv.view(N, self.num_partitions, self.out_channels, T, V)

        # Effective adjacency with edge importance: (K, V, V)
        A_eff = self.A * self.edge_importance

        # Spatial aggregation via einsum:
        # Sum over partition k and source node w -> target node v
        # x_conv: (N, K, C_out, T, W), A_eff: (K, V, W)
        out = torch.einsum("nkctw, kvw -> nctv", x_conv, A_eff)

        out = self.bn(out)
        return self.relu(out)


class TemporalConv(nn.Module):
    """Temporal 1D Convolution Layer along the temporal dimension with kernel size 9."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "Temporal kernel size must be odd for symmetric padding."
        padding = (kernel_size - 1) // 2

        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=(kernel_size, 1),
                stride=(stride, 1),
                padding=(padding, 0),
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(p=dropout, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

        x: (N, C, T, V)

        Returns:
            (N, C_out, T', V)
        """
        return self.net(x)


class STGCNBlock(nn.Module):
    """Spatial-Temporal Graph Convolutional Block.

    Applies Spatial Graph Convolution followed by Temporal 1D Convolution with a residual shortcut.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        stride: int = 1,
        dropout: float = 0.1,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.gcn = SpatialGraphConv(in_channels, out_channels, A)
        self.tcn = TemporalConv(out_channels, out_channels, kernel_size=9, stride=stride, dropout=dropout)
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = None
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

        x: (N, C_in, T, V)

        Returns:
            (N, C_out, T', V)
        """
        res = self.residual(x) if self.residual is not None else 0
        x = self.gcn(x)
        x = self.tcn(x)
        return self.relu(x + res)


class STGCN(nn.Module):
    """Complete Spatial-Temporal Graph Convolutional Network for Pedestrian Prediction.

    Accepts input shape (N, C, T, V, M) or (N, C, T, V), where:
    - N: Batch size
    - C: Input channels (3: x, y, confidence score)
    - T: Temporal observation window (T=20)
    - V: Number of keypoints (COCO-17)
    - M: Number of person instances (e.g., 2 or 1)

    Outputs:
    - Default: Tensor of shape (N, 34) where:
        out[:, :2] -> crossing intent logits
        out[:, 2:] -> future 16-frame hip trajectory coordinates (16*2=32)
      Also provides `.intent` and `.traj` attributes directly on the returned tensor.
    - If return_tuple=True: (intent_logits, traj_coords)
    - If return_dict=True: {'intent': intent_logits, 'traj': traj_coords}
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_joints: int = 17,
        window_size: int = 20,
        pred_len: int = 16,
        num_classes: int = 2,
        channels: Optional[List[int]] = None,
        dropout: float = 0.1,
        graph_strategy: str = "distance",
        max_hop: int = 2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_joints = num_joints
        self.window_size = window_size
        self.pred_len = pred_len
        self.num_classes = num_classes

        # 1. Initialize COCO-17 Graph with distance partitioning
        self.graph = COCOGraph(num_nodes=num_joints, strategy=graph_strategy, max_hop=max_hop)
        A = torch.from_numpy(self.graph.A).float()

        # 2. Data batch normalization over input channels * joints
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        # 3. Backbone ST-GCN layers
        if channels is None:
            channels = [64, 64, 64, 128, 128, 256]

        layers: List[nn.Module] = []
        c_in = in_channels
        # Downsampling strides can be applied at channel increases
        for i, c_out in enumerate(channels):
            # Apply stride=1 or stride=2 on downsampling blocks
            stride = 1
            layers.append(
                STGCNBlock(
                    in_channels=c_in,
                    out_channels=c_out,
                    A=A,
                    stride=stride,
                    dropout=dropout,
                    residual=True,
                )
            )
            c_in = c_out

        self.stgcn_blocks = nn.ModuleList(layers)
        self.out_channels = channels[-1]

        # 4. Multi-task prediction head
        self.head = PedestrianPredictionHead(
            in_features=self.out_channels,
            num_classes=num_classes,
            pred_len=pred_len,
            coord_dim=2,
            hidden_dim=128,
            dropout=0.2,
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ST-GCN backbone to extract global feature vectors.

        Args:
            x: Input tensor of shape (N, C, T, V, M) or (N, C, T, V).

        Returns:
            Features of shape (N, out_channels).
        """
        # Handle 4D or 5D tensor
        if x.dim() == 4:
            x = x.unsqueeze(-1)  # (N, C, T, V, 1)

        N, C, T, V, M = x.size()

        # Reshape to (N * M, C, T, V)
        x = x.permute(0, 4, 1, 2, 3).contiguous().view(N * M, C, T, V)

        # Apply data batch normalization: (N * M, C * V, T)
        x = x.permute(0, 1, 3, 2).contiguous().view(N * M, C * V, T)
        x = self.data_bn(x)
        x = x.view(N * M, C, V, T).permute(0, 1, 3, 2).contiguous()

        # Forward through ST-GCN blocks
        for block in self.stgcn_blocks:
            x = block(x)

        # Global average pooling over T and V: (N * M, C_out, 1, 1) -> (N * M, C_out)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(N * M, self.out_channels)

        # Average pool over instances M: (N, M, C_out) -> (N, C_out)
        x = x.view(N, M, self.out_channels).mean(dim=1)
        return x

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = False,
        return_tuple: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]:
        """Forward pass.

        Args:
            x: Input tensor of shape (N, C, T, V, M) or (N, C, T, V).
            return_dict: If True, returns {'intent': ..., 'traj': ...}.
            return_tuple: If True, returns (intent_logits, traj_coords).

        Returns:
            out: Tensor of shape (N, 34) with attributes .intent and .traj attached,
                 or tuple/dict if explicitly requested.
        """
        N = x.size(0)
        features = self.extract_features(x)
        intent_logits, traj_coords = self.head(features)

        if return_tuple:
            return intent_logits, traj_coords
        if return_dict:
            return {"intent": intent_logits, "traj": traj_coords}

        # Return single combined tensor of shape (N, 34)
        out = torch.cat([intent_logits, traj_coords.reshape(N, -1)], dim=1)
        # Attach convenient attribute access
        out.intent = intent_logits
        out.traj = traj_coords
        return out
