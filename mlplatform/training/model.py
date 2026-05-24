"""Minimal PointNet-style classifier for synthetic LiDAR point clouds.

This is intentionally tiny — the model is throwaway; the *platform* around it
is the actual learning target (AD-005). For a real LiDAR system you would
swap in PointNet++, KPConv, MinkowskiEngine, or a transformer-based 3D
backbone. The platform interface stays the same.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyPointNet(nn.Module):
    """Per-point shared MLP → symmetric max-pool → classifier head.

    Input:  (B, P, 3) float — batch of point clouds
    Output: (B, C)    float — class logits
    """

    def __init__(self, num_classes: int = 5, hidden: int = 64) -> None:
        super().__init__()
        # Shared per-point MLP (1×1 convs over the point dimension)
        self.point_mlp = nn.Sequential(
            nn.Conv1d(3, hidden, kernel_size=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden * 2, kernel_size=1),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(inplace=True),
        )
        # Classifier head on the pooled global feature
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        # points: (B, P, 3) → transpose to (B, 3, P) for Conv1d
        x = points.transpose(1, 2)
        x = self.point_mlp(x)                  # (B, hidden*2, P)
        x = torch.max(x, dim=2).values         # symmetric pool over points → (B, hidden*2)
        return self.classifier(x)


def build_model(num_classes: int) -> nn.Module:
    return TinyPointNet(num_classes=num_classes)


# Re-export F so train.py can do `from mlplatform.training.model import build_model, F` if needed
_ = F
