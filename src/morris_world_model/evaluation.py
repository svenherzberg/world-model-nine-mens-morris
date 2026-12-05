"""Metrics that show whether the model has learned the dynamics."""

from __future__ import annotations

import numpy as np
import torch

from .encoding import action_to_id, decode_state, encode_state
from .game import apply_action, legal_actions
from .losses import prediction_loss
from .model import JEPAWorldModel
from .tensors import TransitionTensors


@torch.no_grad()
def validation_metrics(
    model: JEPAWorldModel, data: TransitionTensors, batch_size: int
) -> dict[str, float]:
    """Prediction loss and latent spread on held-out transitions.

    ``latent_std`` is the standard deviation of the latents across
    positions, averaged over dimensions. If it drops towards zero, the
    encoder maps every position to (almost) the same point: collapse.
    """
    model.eval()
    total_loss = 0.0
    latent_batches = []
    for states, actions, next_states in data.minibatches(batch_size):
        latents, predicted, targets = model(states, actions, next_states)
        batch_loss = prediction_loss(predicted, targets).item()
        total_loss += batch_loss * len(actions)
        latent_batches.append(latents)
    latents = torch.cat(latent_batches)
    return {
        "val_loss": total_loss / len(data),
        "latent_std": latents.std(dim=0).mean().item(),
    }


@torch.no_grad()
def successor_accuracy(
    model: JEPAWorldModel, states: np.ndarray, device: torch.device
) -> float:
    """How often the model knows which position a move leads to.

    For every position, all legal moves are played with the rules
    engine. The model then predicts the latent after each move. A
    prediction counts as correct if, among all real successors of the
    position, it is closest to the right one. Guessing gives roughly
    1 / (number of legal moves).
    """
    model.eval()
    correct = 0
    total = 0
    for features in states:
        state = decode_state(features)
        actions = legal_actions(state)
        if len(actions) < 2:
            continue

        successors = np.stack(
            [encode_state(apply_action(state, a)) for a in actions]
        )
        action_ids = torch.tensor(
            [action_to_id(a, state.to_move) for a in actions], device=device
        )
        current = torch.from_numpy(features).to(device)
        current = current.expand(len(actions), -1)
        successor_tensor = torch.from_numpy(successors).to(device)

        predicted = model.predict_next(current, action_ids)
        targets = model.encode_target(successor_tensor)
        distances = torch.cdist(predicted, targets)

        own = distances.diagonal()
        best = distances.min(dim=1).values
        correct += int((own <= best + 1e-6).sum().item())
        total += len(actions)
    return correct / max(total, 1)
