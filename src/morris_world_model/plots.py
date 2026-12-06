"""Figures. Needs matplotlib (``pip install -e ".[viz]"``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import OutcomeDirection, Phase, Positions
from .data import Outcome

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
    direction: OutcomeDirection,
    path: Path,
    title: str,
) -> None:
    """Three views of the 2D PCA projection plus the "who wins" direction.

    The PCA panels show the two directions of largest variance. The
    fourth panel shows unseen games along the learned direction that
    separates White's wins from Black's.
    """
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    figure, grid = plt.subplots(
        2, 2, figsize=(13, 10), constrained_layout=True
    )
    axes = grid.flatten()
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

    for axis in axes[:3]:
        axis.set_xlabel(f"PC 1 ({100 * variance_share[0]:.0f}% of variance)")
        axis.set_ylabel(f"PC 2 ({100 * variance_share[1]:.0f}% of variance)")

    _plot_outcome_direction(axes[3], direction)
    figure.suptitle(title)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_projections(
    panels: list[tuple[str, np.ndarray]],
    positions: Positions,
    path: Path,
    title: str,
) -> None:
    """One row per 2D map (e.g. trained vs. untrained model), coloured
    by game phase, material balance and how the game ended."""
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    figure, grid = plt.subplots(
        len(panels),
        3,
        figsize=(16, 5 * len(panels)),
        constrained_layout=True,
        squeeze=False,
    )
    style = {"s": 5, "alpha": 0.6, "linewidths": 0}
    limit = max(1, int(np.abs(positions.material).max()))
    for row, (name, points) in enumerate(panels):
        x, y = points[:, 0], points[:, 1]
        for phase, colour in _PHASE_COLOURS.items():
            mask = positions.phases == phase
            grid[row, 0].scatter(
                x[mask], y[mask], c=colour, label=phase.name.lower(), **style
            )
        scatter = grid[row, 1].scatter(
            x,
            y,
            c=positions.material,
            cmap="coolwarm_r",
            vmin=-limit,
            vmax=limit,
            **style,
        )
        figure.colorbar(
            scatter, ax=grid[row, 1], label="white minus black pieces"
        )
        for outcome, colour in _OUTCOME_COLOURS.items():
            mask = positions.outcomes == outcome
            grid[row, 2].scatter(
                x[mask],
                y[mask],
                c=colour,
                label=outcome.name.lower().replace("_", " "),
                **style,
            )
        grid[row, 0].set_ylabel(name, fontsize=13)
        for axis in grid[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    grid[0, 0].set_title("Game phase of the player to move")
    grid[0, 1].set_title("Material balance")
    grid[0, 2].set_title("How the game ended")
    grid[0, 0].legend(markerscale=3)
    grid[0, 2].legend(markerscale=3)
    figure.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_outcome_direction(axis, direction: OutcomeDirection) -> None:
    axis.set_title("Unseen games along the learned 'who wins' direction")
    if len(direction.scores) == 0:
        axis.text(0.5, 0.5, "not enough decided games", ha="center")
        return
    bins = np.linspace(direction.scores.min(), direction.scores.max(), 40)
    for outcome in (Outcome.WHITE_WINS, Outcome.BLACK_WINS):
        axis.hist(
            direction.scores[direction.outcomes == outcome],
            bins=bins,
            density=True,
            alpha=0.6,
            color=_OUTCOME_COLOURS[outcome],
            label=outcome.name.lower().replace("_", " "),
        )
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("score (positive: looks like a White win)")
    axis.set_ylabel("density")
    axis.legend()
