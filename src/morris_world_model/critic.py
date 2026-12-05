"""The critic: what does White score from this latent state?

In LeCun's architecture, the critic is a trainable module that
predicts future cost from the current state, so that the actor can
plan towards good states. Here it is a small network on top of the
frozen world model: input a latent from the target encoder, output
White's expected score, between 0 (Black wins) and 1 (White wins).

It is trained supervised, from the outcomes of recorded games (random
or teacher games, see ``data.py``): no rewards during play, no
reinforcement learning. Games without a winner either count as one
half for each side (``CriticConfig.draws``) or are left out; then the
score is the chance that White wins a decided game.

In play, the critic judges positions the predictor imagined, not real
ones. With ``CriticConfig.imagined_steps`` it also trains on them: the
predictor imagines one to a few actions ahead from a real position,
and the imagined latent gets the result of the game. So the critic
learns to judge imagination, including its typical errors.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .analysis import held_out_games
from .config import CriticConfig
from .data import (
    Outcome,
    OutcomeExamples,
    Transitions,
    outcome_examples,
    rollout_starts,
    white_score,
)
from .model import JEPAWorldModel

logger = logging.getLogger(__name__)


class Critic(nn.Module):
    """Latent state -> logit of White's expected score."""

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
    def white_score(self, latents: torch.Tensor) -> torch.Tensor:
        """White's expected score, one value per latent."""
        return torch.sigmoid(self(latents))


def train_critic(
    world_model: JEPAWorldModel,
    transitions: Transitions,
    config: CriticConfig,
    device: torch.device,
) -> Critic:
    torch.manual_seed(config.seed)
    examples = outcome_examples(transitions, draws=config.draws)
    logger.info(
        "%d positions from %d games (of %d games; draws %s)",
        len(examples.white_score),
        len(np.unique(examples.game_ids)),
        len(np.unique(transitions.game_ids)),
        "count as 1/2" if config.draws else "left out",
    )

    latents, labels = _latents_and_labels(world_model, examples, device)
    game_ids = examples.game_ids
    is_imagined = torch.zeros(len(labels), dtype=torch.bool, device=device)
    if config.imagined_steps:
        imagined, scores, ids = _imagined_examples(
            world_model, transitions, config, device
        )
        logger.info(
            "%d imagined positions, 1 to %d actions ahead",
            len(scores),
            config.imagined_steps,
        )
        latents = torch.cat([latents, imagined])
        labels = torch.cat([labels, scores])
        game_ids = np.concatenate([game_ids, ids])
        is_imagined = torch.cat(
            [is_imagined, torch.ones_like(scores, dtype=torch.bool)]
        )
    is_val = torch.from_numpy(
        held_out_games(game_ids, config.val_fraction, config.seed)
    ).to(device)
    train_x, train_y = latents[~is_val], labels[~is_val]
    val_x, val_y = latents[is_val], labels[is_val]
    val_imagined = is_imagined[is_val]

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
                _log_validation(epoch, critic(val_x), val_y, val_imagined)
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
    world_model: JEPAWorldModel,
    examples: OutcomeExamples,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target-encoder latents: the space the predictor imagines in."""
    features = torch.from_numpy(examples.features).to(device)
    latents = world_model.encode_target(features)
    labels = torch.from_numpy(examples.white_score).to(device)
    return latents, labels


def _log_validation(
    epoch: int,
    logits: torch.Tensor,
    scores: torch.Tensor,
    imagined: torch.Tensor,
) -> None:
    """Loss and winner accuracy on held-out games, real and imagined."""
    loss_fn = nn.BCEWithLogitsLoss()
    parts = [f"critic epoch {epoch:3d}"]
    for name, mask in [("real", ~imagined), ("imagined", imagined)]:
        if mask.any():
            loss = loss_fn(logits[mask], scores[mask]).item()
            accuracy = _winner_accuracy(logits[mask], scores[mask])
            parts.append(
                f"{name}: val loss {loss:.4f}, winner {100 * accuracy:.1f}%"
            )
    logger.info(" | ".join(parts))


def _imagined_examples(
    world_model: JEPAWorldModel,
    transitions: Transitions,
    config: CriticConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Latents the predictor imagines, labelled with the game's result.

    About as many as there are real positions, spread evenly over 1 to
    ``config.imagined_steps`` actions ahead. Imagined exactly as in the
    search: the encoder's view of a real position, then the predictor.
    """
    games = transitions
    if not config.draws:
        games = transitions.subset(transitions.outcomes != Outcome.UNDECIDED)
    rng = np.random.default_rng(config.seed)
    per_steps = max(1, len(games) // config.imagined_steps)
    latents, scores, ids = [], [], []
    for steps in range(1, config.imagined_steps + 1):
        starts = rollout_starts(games.game_ids, steps)
        if not len(starts):
            continue
        size = min(per_steps, len(starts))
        starts = np.sort(rng.choice(starts, size=size, replace=False))
        for chunk in np.array_split(starts, max(1, len(starts) // 8192)):
            states = torch.from_numpy(games.states[chunk]).to(device)
            actions = games.actions[chunk[:, None] + np.arange(steps)]
            with torch.no_grad():
                _, predictions = world_model.rollout(
                    states, torch.from_numpy(actions).to(device)
                )
            latents.append(predictions[:, -1])
        scores.append(white_score(games.outcomes[starts]))
        ids.append(games.game_ids[starts])
    if not latents:
        empty = torch.empty(0, world_model.config.latent_dim, device=device)
        return empty, torch.empty(0, device=device), np.empty(0, dtype=int)
    return (
        torch.cat(latents),
        torch.from_numpy(np.concatenate(scores)).to(device),
        np.concatenate(ids),
    )


def _winner_accuracy(logits: torch.Tensor, scores: torch.Tensor) -> float:
    """How often the critic names the winner, over decided games."""
    decided = scores != 0.5
    if not decided.any():
        return float("nan")
    named = (logits[decided] > 0).float()
    return (named == scores[decided]).float().mean().item()
