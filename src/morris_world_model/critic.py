"""The critic: how likely is White to win from this latent state?

In LeCun's architecture, the critic is a trainable module that
predicts future cost from the current state, so that the actor can
plan towards good states. Here it is a small network on top of the
frozen world model: input a latent from the target encoder, output
the probability that White wins.

It is trained supervised, from the outcomes of observed games: no
rewards during play, no reinforcement learning. Undecided games
(cut off at the ply limit) carry no label and are left out.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .analysis import Outcome, Positions, collect_positions, held_out_games
from .config import CriticConfig
from .model import JEPAWorldModel

logger = logging.getLogger(__name__)


class Critic(nn.Module):
    """Latent state -> logit of "White wins"."""

    def __init__(self, latent_dim: int, hidden_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.net(latents).squeeze(-1)

    @torch.no_grad()
    def white_wins(self, latents: torch.Tensor) -> torch.Tensor:
        """Probability that White wins, one value per latent."""
        return torch.sigmoid(self(latents))


def train_critic(
    world_model: JEPAWorldModel,
    config: CriticConfig,
    device: torch.device,
) -> Critic:
    torch.manual_seed(config.seed)
    positions = collect_positions(
        config.num_games,
        config.max_plies,
        config.max_positions,
        config.seed,
        include_final=True,
    )
    decided = positions.subset(positions.outcomes != Outcome.UNDECIDED)
    logger.info(
        "%d positions from %d decided games (of %d games)",
        len(decided),
        len(np.unique(decided.game_ids)),
        config.num_games,
    )

    latents, labels = _latents_and_labels(world_model, decided, device)
    is_val = torch.from_numpy(
        held_out_games(decided.game_ids, config.val_fraction, config.seed)
    ).to(device)
    train_x, train_y = latents[~is_val], labels[~is_val]
    val_x, val_y = latents[is_val], labels[is_val]

    critic = Critic(world_model.config.latent_dim, config.hidden_dim)
    critic = critic.to(device)
    optimizer = torch.optim.AdamW(critic.parameters(), lr=config.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(config.seed)

    for epoch in range(1, config.epochs + 1):
        critic.train()
        order = torch.randperm(len(train_x), generator=generator)
        for start in range(0, len(order), config.batch_size):
            index = order[start : start + config.batch_size].to(device)
            loss = loss_fn(critic(train_x[index]), train_y[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == config.epochs:
            critic.eval()
            with torch.no_grad():
                logits = critic(val_x)
                val_loss = loss_fn(logits, val_y).item()
                accuracy = ((logits > 0).float() == val_y).float().mean()
            logger.info(
                "critic epoch %3d | val loss %.4f | winner accuracy %.1f%%",
                epoch,
                val_loss,
                100 * accuracy.item(),
            )
    return critic.eval()


def save_critic(critic: Critic, config: CriticConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latent_dim": critic.latent_dim,
            "hidden_dim": critic.hidden_dim,
            "config": asdict(config),
            "state_dict": critic.state_dict(),
        },
        path,
    )


def load_critic(path: Path, device: torch.device | str = "cpu") -> Critic:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    critic = Critic(checkpoint["latent_dim"], checkpoint["hidden_dim"])
    critic.load_state_dict(checkpoint["state_dict"])
    return critic.to(device).eval()


def _latents_and_labels(
    world_model: JEPAWorldModel, positions: Positions, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target-encoder latents: the space the predictor imagines in."""
    features = torch.from_numpy(positions.features).to(device)
    latents = world_model.encode_target(features)
    labels = torch.from_numpy(
        (positions.outcomes == Outcome.WHITE_WINS).astype(np.float32)
    ).to(device)
    return latents, labels
