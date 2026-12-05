"""JEPA world model: encoder, EMA target encoder and predictor.

    latent    = encoder(state)
    predicted = predictor(latent, action)
    target    = target_encoder(next_state)
    loss      = || predicted - target ||^2

Everything happens in latent space: the model never reconstructs a
board. The target encoder is not trained by gradient descent. It is a slowly
moving average of the encoder and provides stable targets, which keeps
the latents from collapsing without needing a decoder.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .config import ModelConfig


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    """Two hidden layers with LayerNorm and GELU."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


class StateEncoder(nn.Module):
    """Maps encoded board states to latent vectors."""

    def __init__(self, state_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.net = _mlp(state_dim, hidden_dim, latent_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


class Predictor(nn.Module):
    """Predicts the next latent state from the current one and a move."""

    def __init__(
        self,
        latent_dim: int,
        num_actions: int,
        action_dim: int,
        hidden_dim: int,
    ):
        super().__init__()
        self.action_embedding = nn.Embedding(num_actions, action_dim)
        self.net = _mlp(latent_dim + action_dim, hidden_dim, latent_dim)

    def forward(
        self, latents: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        inputs = torch.cat([latents, self.action_embedding(actions)], dim=-1)
        # A move changes only a few points, so the predictor learns the
        # change of the latent rather than the whole next latent.
        return latents + self.net(inputs)


class JEPAWorldModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = StateEncoder(
            config.state_dim, config.hidden_dim, config.latent_dim
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_encoder.requires_grad_(False)
        self.predictor = Predictor(
            config.latent_dim,
            config.num_actions,
            config.action_dim,
            config.hidden_dim,
        )

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return latents, predicted next latents and their targets."""
        latents = self.encoder(states)
        predicted = self.predictor(latents, actions)
        with torch.no_grad():
            targets = self.target_encoder(next_states)
        return latents, predicted, targets

    def rollout(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Imagine several steps ahead, each from the previous prediction.

        ``actions`` has shape (batch, steps). Returns the latents of the
        start positions and the predictions, shape (batch, steps, dim).
        This is exactly how the planner uses the predictor.
        """
        latents = self.encoder(states)
        current = latents
        predictions = []
        for step in range(actions.shape[1]):
            current = self.predictor(current, actions[:, step])
            predictions.append(current)
        return latents, torch.stack(predictions, dim=1)

    @torch.no_grad()
    def predict_next(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Imagine the latent state after ``actions`` (used for planning)."""
        return self.predictor(self.encoder(states), actions)

    @torch.no_grad()
    def encode_target(self, states: torch.Tensor) -> torch.Tensor:
        """Latents in the space the predictor aims at, e.g. for goals."""
        return self.target_encoder(states)

    @torch.no_grad()
    def update_target_encoder(self) -> None:
        """target <- decay * target + (1 - decay) * encoder"""
        decay = self.config.ema_decay
        for online, target in zip(
            self.encoder.parameters(),
            self.target_encoder.parameters(),
            strict=True,
        ):
            target.mul_(decay).add_(online, alpha=1.0 - decay)


def save_checkpoint(model: JEPAWorldModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(model.config),
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path, device: torch.device | str = "cpu"
) -> JEPAWorldModel:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = JEPAWorldModel(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device)
