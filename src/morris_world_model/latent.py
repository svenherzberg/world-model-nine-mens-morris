"""Latent-space report: probes, PCA and a figure for a trained model."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import torch

from .analysis import (
    ProbeResults,
    collect_positions,
    outcome_direction,
    pca_2d,
    probe,
)
from .config import LatentConfig
from .device import resolve_device
from .model import load_checkpoint

logger = logging.getLogger(__name__)


def run_latent_analysis(checkpoint_path: Path, config: LatentConfig) -> None:
    device = resolve_device(config.device)
    model = load_checkpoint(checkpoint_path, device)
    positions = collect_positions(
        config.num_games, config.max_plies, config.max_positions, config.seed
    )
    logger.info(
        "%d positions from %d new games (seed %d)",
        len(positions),
        config.num_games,
        config.seed,
    )

    with torch.no_grad():
        features = torch.from_numpy(positions.features).to(device)
        latents = model.encode_target(features).cpu().numpy()

    # The raw features are the baseline: what can a linear probe read
    # off the input itself, before any learning?
    _log_probes("raw state features", probe(positions.features, positions))
    _log_probes("latents", probe(latents, positions))

    points, share = pca_2d(latents)
    logger.info(
        "PCA: the first two components explain %.0f%% and %.0f%% "
        "of the latent variance",
        100 * share[0],
        100 * share[1],
    )

    if config.figure is not None:
        from .plots import plot_latent_space

        plot_latent_space(
            points,
            share,
            positions,
            outcome_direction(latents, positions),
            config.figure,
            title="Latent space of the world model (PCA)",
        )
        logger.info("saved figure to %s", config.figure)


def _log_probes(name: str, results: ProbeResults) -> None:
    logger.info(
        "linear probes on %s: phase %s (chance %s), "
        "material R^2 %.3f, outcome %s (chance %s)",
        name,
        _percent(results.phase_accuracy),
        _percent(results.phase_chance),
        results.material_r2,
        _percent(results.outcome_accuracy),
        _percent(results.outcome_chance),
    )


def _percent(value: float) -> str:
    """``n/a`` for probes that could not be measured."""
    return "n/a" if math.isnan(value) else f"{100 * value:.1f}%"
