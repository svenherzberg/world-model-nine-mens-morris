"""Latent-space report: probes, PCA and a figure for a trained model."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from .analysis import ProbeResults, collect_positions, pca_2d, probe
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
            config.figure,
            title="Latent space of the world model (PCA)",
        )
        logger.info("saved figure to %s", config.figure)


def _log_probes(name: str, results: ProbeResults) -> None:
    logger.info(
        "linear probes on %s: phase %.1f%% (chance %.1f%%), "
        "material R^2 %.3f, outcome %.1f%% (chance %.1f%%)",
        name,
        100 * results.phase_accuracy,
        100 * results.phase_chance,
        results.material_r2,
        100 * results.outcome_accuracy,
        100 * results.outcome_chance,
    )
