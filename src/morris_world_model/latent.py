"""Latent-space report: probes, PCA and a figure for a trained model.

Two baselines keep the report honest: the raw state features (what a
linear probe reads off the input itself), and, with
``LatentConfig.untrained``, a randomly initialised model of the same
shape (what random features give without any learning).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch

from .analysis import (
    Positions,
    ProbeResults,
    collect_positions,
    outcome_direction,
    pca_2d,
    probe,
    tsne_2d,
)
from .config import LatentConfig, ModelConfig
from .device import resolve_device
from .model import JEPAWorldModel, load_checkpoint

logger = logging.getLogger(__name__)


def run_latent_analysis(
    checkpoint_path: Path | None, config: LatentConfig
) -> None:
    device = resolve_device(config.device)
    if config.untrained:
        torch.manual_seed(config.seed)
        model = JEPAWorldModel(ModelConfig()).to(device).eval()
        name = "latents of an untrained model"
    elif checkpoint_path is None:
        raise ValueError("a trained model needs a checkpoint")
    else:
        model = load_checkpoint(checkpoint_path, device)
        name = "latents"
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
    _log_probes(name, probe(latents, positions))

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


def run_tsne_comparison(
    checkpoint_path: Path, config: LatentConfig, path: Path
) -> None:
    """t-SNE maps of the raw board features, the trained model and an
    untrained one of the same shape, on the same positions: what the
    map shows only for the trained model was learned."""
    device = resolve_device(config.device)
    positions = collect_positions(
        config.num_games, config.max_plies, config.max_positions, config.seed
    )
    trained = load_checkpoint(checkpoint_path, device)
    torch.manual_seed(config.seed)
    untrained = JEPAWorldModel(ModelConfig()).to(device).eval()
    panels = [("raw board features", tsne_2d(positions.features, config.seed))]
    for name, model in (
        ("trained world model", trained),
        ("untrained, same shape", untrained),
    ):
        latents = _target_latents(model, positions, device)
        panels.append((name, tsne_2d(latents, config.seed)))
        logger.info("t-SNE of the %s done", name)

    from .plots import plot_projections

    plot_projections(
        panels,
        positions,
        path,
        title=f"t-SNE of the latent space, {len(positions)} positions "
        "from new random games",
    )
    logger.info("saved figure to %s", path)


def _target_latents(
    model: JEPAWorldModel, positions: Positions, device: torch.device
) -> np.ndarray:
    with torch.no_grad():
        features = torch.from_numpy(positions.features).to(device)
        return model.encode_target(features).cpu().numpy()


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
