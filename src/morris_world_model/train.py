"""Training loop for the JEPA world model."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig, TrainConfig
from .data import load_transitions, split_by_game
from .evaluation import successor_accuracy, validation_metrics
from .losses import prediction_loss, variance_penalty
from .model import JEPAWorldModel, save_checkpoint
from .tensors import TransitionTensors

logger = logging.getLogger(__name__)

COLLAPSE_STD = 1e-2  # warn if the latents spread less than this


def resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA if available, otherwise the CPU.

    The model is small enough that the CPU is usually as fast as Apple's
    MPS backend; pass ``mps`` explicitly to try it.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train(
    data_path: Path,
    checkpoint_path: Path,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> JEPAWorldModel:
    torch.manual_seed(train_config.seed)
    device = resolve_device(train_config.device)

    transitions = load_transitions(data_path)
    train_data, val_data = split_by_game(
        transitions, train_config.val_fraction, train_config.seed
    )
    logger.info(
        "%d training and %d validation transitions, device: %s",
        len(train_data),
        len(val_data),
        device,
    )
    train_tensors = TransitionTensors.from_transitions(train_data, device)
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

    for epoch in range(1, train_config.epochs + 1):
        train_loss = _train_epoch(
            model, optimizer, train_tensors, train_config, generator
        )
        metrics = validation_metrics(
            model, val_tensors, train_config.batch_size
        )
        accuracy = successor_accuracy(model, eval_positions, device)
        logger.info(
            "epoch %3d | train loss %.4f | val loss %.4f | "
            "latent std %.3f | successor acc %5.1f%%",
            epoch,
            train_loss,
            metrics["val_loss"],
            metrics["latent_std"],
            100 * accuracy,
        )
        if metrics["latent_std"] < COLLAPSE_STD:
            logger.warning("Latents are collapsing. Try --variance-weight 1.0")

    save_checkpoint(model, checkpoint_path)
    logger.info("saved model to %s", checkpoint_path)
    return model


def _train_epoch(
    model: JEPAWorldModel,
    optimizer: torch.optim.Optimizer,
    data: TransitionTensors,
    config: TrainConfig,
    generator: torch.Generator,
) -> float:
    model.train()
    total_loss = 0.0
    batches = data.minibatches(
        config.batch_size, shuffle=True, generator=generator
    )
    for states, actions, next_states in batches:
        latents, predicted, targets = model(states, actions, next_states)
        loss = prediction_loss(predicted, targets)
        if config.variance_weight > 0:
            loss = loss + config.variance_weight * variance_penalty(latents)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.update_target_encoder()

        total_loss += loss.item() * len(actions)
    return total_loss / len(data)


def _sample_positions(states: np.ndarray, count: int, seed: int) -> np.ndarray:
    """A fixed random sample, so accuracies are comparable per epoch."""
    rng = np.random.default_rng(seed)
    index = rng.choice(
        len(states), size=min(count, len(states)), replace=False
    )
    return states[index]
