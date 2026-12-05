"""Training objectives."""

from __future__ import annotations

import torch
from torch import nn


def prediction_loss(
    predicted: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """JEPA loss: squared L2 distance in latent space."""
    return nn.functional.mse_loss(predicted, targets)


def variance_penalty(
    latents: torch.Tensor, target_std: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    """Penalise latent dimensions whose spread across the batch shrinks.

    The variance term of VICReg. Only used if the EMA target encoder
    alone does not prevent collapse (``TrainConfig.variance_weight``).
    """
    std = torch.sqrt(latents.var(dim=0) + eps)
    return torch.relu(target_std - std).mean()
