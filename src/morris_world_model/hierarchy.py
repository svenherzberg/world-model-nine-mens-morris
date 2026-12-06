"""A second, coarser level for the world model, in the spirit of H-JEPA.

The world model imagines one move at a time. Over 12 moves its small
errors add up. The macro model jumps four moves at once:

    macro     = action_encoder(move 1, ..., move 4)
    latent'   = macro_predictor(latent, macro)

It works in the world model's latent space, which stays frozen: the
inputs come from its encoder, the targets from its target encoder.
That is the simpler of the two published variants (one shared space,
as in HWM); H-JEPA proper gives every level a space of its own.

The macro actions are learned vectors, not moves. A planner can search
over them to find subgoals: positions, imagined at the coarse level,
that lie on the way to the goal.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import MacroConfig
from .data import Transitions, split_by_game
from .encoding import NUM_ACTIONS
from .losses import prediction_loss
from .model import JEPAWorldModel, _mlp
from .tensors import RolloutBatch, RolloutTensors

logger = logging.getLogger(__name__)


class MacroModel(nn.Module):
    """Imagines ``steps`` moves in one jump."""

    macro_mean: torch.Tensor
    macro_std: torch.Tensor

    def __init__(self, latent_dim: int, config: MacroConfig):
        super().__init__()
        self.latent_dim = latent_dim
        self.config = config
        self.action_embedding = nn.Embedding(NUM_ACTIONS, config.action_dim)
        self.action_encoder = _mlp(
            config.steps * config.action_dim,
            config.hidden_dim,
            config.macro_dim,
        )
        self.predictor = _mlp(
            latent_dim + config.macro_dim, config.hidden_dim, latent_dim
        )
        # Where real macro actions lie, so that a planner searching
        # over them stays among the ones seen in training.
        self.register_buffer("macro_mean", torch.zeros(config.macro_dim))
        self.register_buffer("macro_std", torch.ones(config.macro_dim))

    @property
    def steps(self) -> int:
        return self.config.steps

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Action ids, shape (batch, steps), to macro actions."""
        embedded = self.action_embedding(actions).flatten(start_dim=1)
        return self.action_encoder(embedded)

    def predict(
        self, latents: torch.Tensor, macros: torch.Tensor
    ) -> torch.Tensor:
        """The latent ``steps`` moves later."""
        inputs = torch.cat([latents, macros], dim=-1)
        return latents + self.predictor(inputs)

    def jump(
        self, latents: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        return self.predict(latents, self.encode_actions(actions))

    def rollout(
        self, latents: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Jumps along ``actions``, shape (batch, jumps * steps).

        Returns the latent after every jump, shape (batch, jumps, dim).
        """
        jumps = actions.shape[1] // self.steps
        current = latents
        predictions = []
        for jump in range(jumps):
            moves = actions[:, jump * self.steps : (jump + 1) * self.steps]
            current = self.jump(current, moves)
            predictions.append(current)
        return torch.stack(predictions, dim=1)


def train_macro(
    world_model: JEPAWorldModel,
    transitions: Transitions,
    config: MacroConfig,
    device: torch.device,
) -> MacroModel:
    """Train the macro model on a frozen world model.

    Games are split as for the world model (same fraction and seed), so
    the validation games are new to both levels.
    """
    torch.manual_seed(config.seed)
    world_model = world_model.eval().requires_grad_(False)
    window = config.steps * config.jumps
    train_data, val_data = split_by_game(
        transitions, config.val_fraction, config.seed
    )
    train_tensors = RolloutTensors.from_transitions(train_data, window, device)
    val_tensors = RolloutTensors.from_transitions(val_data, window, device)
    logger.info(
        "%d training and %d validation windows of %d moves (%d jumps)",
        len(train_tensors),
        len(val_tensors),
        window,
        config.jumps,
    )

    macro = MacroModel(world_model.config.latent_dim, config).to(device)
    optimizer = torch.optim.AdamW(
        macro.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    generator = torch.Generator().manual_seed(config.seed)
    for epoch in range(1, config.epochs + 1):
        macro.train()
        total = 0.0
        for batch in train_tensors.minibatches(
            config.batch_size, shuffle=True, generator=generator
        ):
            predicted, targets = _jump_and_targets(world_model, macro, batch)
            loss = prediction_loss(predicted, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch.actions)
        val_loss = _validation_loss(world_model, macro, val_tensors, config)
        logger.info(
            "epoch %3d | train loss %.4f | val loss %.4f",
            epoch,
            total / max(len(train_tensors), 1),
            val_loss,
        )
    _set_macro_prior(macro, train_tensors, config.batch_size)
    report_imagination(world_model, macro, val_tensors, config.batch_size)
    return macro.eval()


@torch.no_grad()
def report_imagination(
    world_model: JEPAWorldModel,
    macro: MacroModel,
    data: RolloutTensors,
    batch_size: int,
) -> dict[str, list[float]]:
    """How far the imagined latents lie from the real ones.

    Compares, after every jump, the world model imagining one move at a
    time with the macro model jumping. Two measures on held-out games:

    * the mean distance to the target encoder's latent of the real
      position, next to the mean distance between two different real
      positions of the batch (the scale);
    * how often the real position is the nearest of the batch's real
      positions at that depth (as a planner would need it to be).
    """
    macro.eval()
    steps = macro.steps
    sums: dict[str, np.ndarray] = {}
    count = 0
    for batch in data.minibatches(batch_size):
        latents, single = world_model.rollout(batch.states, batch.actions)
        jumped = macro.rollout(latents, batch.actions)
        ends = torch.arange(steps - 1, batch.actions.shape[1], steps)
        targets = world_model.encode_target(batch.next_states[:, ends])
        results = {
            "single steps": _depth_measures(single[:, ends], targets),
            "jumps": _depth_measures(jumped, targets),
            "scale": _depth_measures(targets.roll(1, dims=0), targets),
        }
        for name, values in results.items():
            sums[name] = sums.get(name, 0) + values * len(batch.actions)
        count += len(batch.actions)
    report = {name: (total / count).tolist() for name, total in sums.items()}
    depths = data.steps // steps
    for jump in range(depths):
        logger.info(
            "after %2d moves | distance to the real latent: single steps "
            "%.3f, jumps %.3f (two different positions: %.3f) | real "
            "position nearest: single steps %.1f%%, jumps %.1f%%",
            (jump + 1) * steps,
            report["single steps"][jump],
            report["jumps"][jump],
            report["scale"][jump],
            100 * report["single steps"][depths + jump],
            100 * report["jumps"][depths + jump],
        )
    return report


def save_macro(macro: MacroModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latent_dim": macro.latent_dim,
            "config": asdict(macro.config),
            "state_dict": macro.state_dict(),
        },
        path,
    )


def load_macro(path: Path, device: torch.device | str = "cpu") -> MacroModel:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    macro = MacroModel(
        checkpoint["latent_dim"], MacroConfig(**checkpoint["config"])
    )
    macro.load_state_dict(checkpoint["state_dict"])
    return macro.to(device).eval()


def _jump_and_targets(
    world_model: JEPAWorldModel, macro: MacroModel, batch: RolloutBatch
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        latents = world_model.encoder(batch.states)
        ends = torch.arange(
            macro.steps - 1, batch.actions.shape[1], macro.steps
        )
        targets = world_model.encode_target(batch.next_states[:, ends])
    return macro.rollout(latents, batch.actions), targets


@torch.no_grad()
def _validation_loss(
    world_model: JEPAWorldModel,
    macro: MacroModel,
    data: RolloutTensors,
    config: MacroConfig,
) -> float:
    macro.eval()
    total = 0.0
    for batch in data.minibatches(config.batch_size):
        predicted, targets = _jump_and_targets(world_model, macro, batch)
        total += prediction_loss(predicted, targets).item() * len(
            batch.actions
        )
    return total / max(len(data), 1)


@torch.no_grad()
def _set_macro_prior(
    macro: MacroModel, data: RolloutTensors, batch_size: int
) -> None:
    """Mean and spread of the macro actions of real move sequences."""
    macro.eval()
    vectors = [
        macro.encode_actions(batch.actions[:, : macro.steps])
        for batch in data.minibatches(batch_size)
    ]
    stacked = torch.cat(vectors)
    macro.macro_mean.copy_(stacked.mean(dim=0))
    macro.macro_std.copy_(stacked.std(dim=0).clamp_min(1e-4))


def _depth_measures(
    predicted: torch.Tensor, targets: torch.Tensor
) -> np.ndarray:
    """Per depth: mean distance, then share whose own target is nearest.

    ``predicted`` and ``targets`` have shape (batch, depths, dim).
    """
    distances = torch.linalg.vector_norm(predicted - targets, dim=-1)
    nearest = []
    for depth in range(targets.shape[1]):
        pairwise = torch.cdist(predicted[:, depth], targets[:, depth])
        own = torch.arange(len(pairwise), device=pairwise.device)
        nearest.append((pairwise.argmin(dim=1) == own).float().mean().item())
    return np.concatenate(
        [distances.mean(dim=0).cpu().numpy(), np.array(nearest)]
    )
