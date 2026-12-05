"""Training loop for the JEPA world model."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig, TrainConfig
from .data import load_many, split_by_game
from .device import resolve_device
from .evaluation import successor_accuracy, validation_metrics
from .losses import prediction_loss, variance_penalty
from .model import JEPAWorldModel, load_checkpoint, save_checkpoint
from .tensors import RolloutTensors, TransitionTensors

logger = logging.getLogger(__name__)

COLLAPSE_STD = 1e-2  # warn if the latents spread less than this


def train(
    data_paths: Sequence[Path],
    checkpoint_path: Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> JEPAWorldModel:
    torch.manual_seed(train_config.seed)
    device = resolve_device(train_config.device)

    transitions = load_many(data_paths)
    train_data, val_data = split_by_game(
        transitions, train_config.val_fraction, train_config.seed
    )
    logger.info(
        "%d training and %d validation transitions, "
        "%d-step rollouts, device: %s",
        len(train_data),
        len(val_data),
        train_config.rollout_steps,
        device,
    )
    train_tensors = RolloutTensors.from_transitions(
        train_data, train_config.rollout_steps, device
    )
    val_tensors = TransitionTensors.from_transitions(val_data, device)
    eval_positions = _sample_positions(
        val_data.states, train_config.eval_states, train_config.seed
    )

    model = JEPAWorldModel(model_config).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    generator = torch.Generator().manual_seed(train_config.seed)

    # Later epochs are not always better (see developer-notes), so the
    # checkpoint always holds the epoch with the best successor accuracy.
    best_accuracy = -1.0
    best_epoch = 0
    for epoch in range(1, train_config.epochs + 1):
        train_loss = _train_epoch(
            model, optimizer, train_tensors, train_config, generator
        )
        metrics = validation_metrics(
            model, val_tensors, train_config.batch_size
        )
        accuracy = successor_accuracy(model, eval_positions, device)

        is_best = accuracy > best_accuracy
        if is_best:
            best_accuracy, best_epoch = accuracy, epoch
            save_checkpoint(model, checkpoint_path)

        logger.info(
            "epoch %3d | train loss %.4f | val loss %.4f | "
            "latent std %.3f | successor acc %5.1f%%%s",
            epoch,
            train_loss,
            metrics["val_loss"],
            metrics["latent_std"],
            100 * accuracy,
            "  * best" if is_best else "",
        )
        if metrics["latent_std"] < COLLAPSE_STD:
            logger.warning("Latents are collapsing. Try --variance-weight 1.0")

    logger.info(
        "saved epoch %d (successor acc %.1f%%) to %s",
        best_epoch,
        100 * best_accuracy,
        checkpoint_path,
    )
    return load_checkpoint(checkpoint_path, device)


def _train_epoch(
    model: JEPAWorldModel,
    optimizer: torch.optim.Optimizer,
    data: RolloutTensors,
    config: TrainConfig,
    generator: torch.Generator,
) -> float:
    """One pass over all rollout windows.

    The predictor imagines ``rollout_steps`` moves ahead, each from its
    own previous prediction, and every step is compared with the target
    encoder's latent of the real position. With one step this is plain
    single-step JEPA training.
    """
    model.train()
    total_loss = 0.0
    batches = data.minibatches(
        config.batch_size, shuffle=True, generator=generator
    )
    for batch in batches:
        latents, predicted = model.rollout(batch.states, batch.actions)
        targets = model.encode_target(batch.next_states)
        loss = prediction_loss(predicted, targets)
        if config.variance_weight > 0:
            loss = loss + config.variance_weight * variance_penalty(latents)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.update_target_encoder()

        total_loss += loss.item() * len(batch.actions)
    return total_loss / len(data)


def _sample_positions(states: np.ndarray, count: int, seed: int) -> np.ndarray:
    """A fixed random sample, so accuracies are comparable per epoch."""
    rng = np.random.default_rng(seed)
    index = rng.choice(
        len(states), size=min(count, len(states)), replace=False
    )
    return states[index]
