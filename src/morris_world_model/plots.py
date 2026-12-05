"""Figures. Needs matplotlib (``pip install -e ".[viz]"``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import Outcome, Phase, Positions

_PHASE_COLOURS = {
    Phase.PLACING: "#4C72B0",
    Phase.MOVING: "#DD8452",
    Phase.FLYING: "#55A868",
}
_OUTCOME_COLOURS = {
    Outcome.WHITE_WINS: "#4C72B0",
    Outcome.BLACK_WINS: "#C44E52",
    Outcome.UNDECIDED: "#BBBBBB",
}


def plot_latent_space(
    points: np.ndarray,
    variance_share: np.ndarray,
    positions: Positions,
    path: Path,
    title: str,
) -> None:
    """Three views of the same 2D projection, saved as an image."""
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    x, y = points[:, 0], points[:, 1]
    style = {"s": 6, "alpha": 0.6, "linewidths": 0}

    for phase, colour in _PHASE_COLOURS.items():
        mask = positions.phases == phase
        axes[0].scatter(
            x[mask], y[mask], c=colour, label=phase.name.lower(), **style
        )
    axes[0].set_title("Game phase of the player to move")
    axes[0].legend(markerscale=3)

    limit = max(1, int(np.abs(positions.material).max()))
    scatter = axes[1].scatter(
        x,
        y,
        c=positions.material,
        cmap="coolwarm_r",
        vmin=-limit,
        vmax=limit,
        **style,
    )
    figure.colorbar(scatter, ax=axes[1], label="white minus black pieces")
    axes[1].set_title("Material balance")

    for outcome, colour in _OUTCOME_COLOURS.items():
        mask = positions.outcomes == outcome
        axes[2].scatter(
            x[mask],
            y[mask],
            c=colour,
            label=outcome.name.lower().replace("_", " "),
            **style,
        )
    axes[2].set_title("How the game ended")
    axes[2].legend(markerscale=3)

    for axis in axes:
        axis.set_xlabel(f"PC 1 ({100 * variance_share[0]:.0f}% of variance)")
        axis.set_ylabel(f"PC 2 ({100 * variance_share[1]:.0f}% of variance)")
    figure.suptitle(title)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
