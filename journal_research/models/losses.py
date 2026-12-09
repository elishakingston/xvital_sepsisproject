"""Loss functions for imbalanced early sepsis prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss for severe ICU class imbalance."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        p = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * torch.pow(1.0 - p_t, self.gamma) * bce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedBCEWithLogitsLoss(nn.Module):
    """Weighted Binary Cross Entropy with positive class weight."""

    def __init__(self, pos_weight: float = 10.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets.float(), pos_weight=self.pos_weight)


def build_loss_fn(loss_name: str, focal_alpha: float = 0.75, focal_gamma: float = 2.0, pos_weight: float = 10.0) -> nn.Module:
    name = loss_name.lower()
    if name == "focal":
        return FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    if name in ("weighted_bce", "bce"):
        return WeightedBCEWithLogitsLoss(pos_weight=pos_weight)
    raise ValueError(f"Unsupported loss function: {loss_name}")
