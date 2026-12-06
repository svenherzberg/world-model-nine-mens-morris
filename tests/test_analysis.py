from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conftest import make_state
from morris_world_model.analysis import (
    Phase,
    collect_positions,
    game_phase,
    material,
    outcome_direction,
    pca_2d,
    probe,
)
from morris_world_model.data import Outcome
from morris_world_model.game import Player


def test_game_phase_and_material() -> None:
    placing = make_state(white=[0], black=[1], in_hand=(8, 8))
    moving = make_state(white=[0, 1, 2, 3], black=[9, 10, 11])
    flying = make_state(white=[0, 1, 2], black=[9, 10, 11, 12])
    assert game_phase(placing) is Phase.PLACING
    assert game_phase(moving) is Phase.MOVING
    assert game_phase(flying) is Phase.FLYING
    assert material(moving) == 1
    assert material(make_state([0], [1], Player.BLACK, (8, 6))) == 2


def test_collect_positions_is_consistent() -> None:
    positions = collect_positions(
        num_games=10, max_plies=60, max_positions=300, seed=1
    )
    n = len(positions)
    assert 0 < n <= 300
    assert positions.features.shape[0] == n
    assert set(np.unique(positions.phases)) <= set(Phase)
    assert set(np.unique(positions.outcomes)) <= set(Outcome)


def test_pca_finds_the_main_direction() -> None:
    rng = np.random.default_rng(0)
    line = rng.normal(size=(200, 1)) * np.array([[3.0, 0.0, 0.0]])
    noise = rng.normal(scale=0.01, size=(200, 3))
    points, share = pca_2d(line + noise)
    assert points.shape == (200, 2)
    assert share[0] > 0.99


def test_probes_read_properties_off_the_raw_features() -> None:
    positions = collect_positions(
        num_games=40, max_plies=120, max_positions=3000, seed=2
    )
    results = probe(positions.features, positions)
    # Phase and material are linear functions of the encoded state.
    assert results.phase_accuracy > 0.9
    assert results.material_r2 > 0.99
    assert 0.0 <= results.outcome_accuracy <= 1.0


def test_plot_latent_space(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from morris_world_model.plots import plot_latent_space

    positions = collect_positions(
        num_games=5, max_plies=60, max_positions=200, seed=1
    )
    points, share = pca_2d(positions.features)
    direction = outcome_direction(positions.features, positions)
    path = tmp_path / "latent.png"
    plot_latent_space(points, share, positions, direction, path, "test")
    assert path.stat().st_size > 0


def test_probe_without_two_classes_is_not_measured() -> None:
    positions = collect_positions(
        num_games=2, max_plies=20, max_positions=100, seed=1
    )
    # Games this short are never decided: no outcome to tell apart.
    results = probe(positions.features, positions)
    assert np.isnan(results.outcome_accuracy)


def test_outcome_direction_separates_unseen_winners() -> None:
    positions = collect_positions(
        num_games=60, max_plies=200, max_positions=5000, seed=2
    )
    direction = outcome_direction(positions.features, positions)
    white = direction.scores[direction.outcomes == Outcome.WHITE_WINS]
    black = direction.scores[direction.outcomes == Outcome.BLACK_WINS]
    assert len(white) > 0 and len(black) > 0
    assert white.mean() > black.mean()


def test_latent_report_on_an_untrained_model(caplog) -> None:
    pytest.importorskip("torch")
    import logging

    from morris_world_model.config import LatentConfig
    from morris_world_model.latent import run_latent_analysis

    config = LatentConfig(
        num_games=6, max_positions=200, figure=None, untrained=True
    )
    with caplog.at_level(logging.INFO):
        run_latent_analysis(None, config)
    assert "latents of an untrained model" in caplog.text


def test_tsne_maps_two_dimensions() -> None:
    pytest.importorskip("sklearn")
    from morris_world_model.analysis import tsne_2d

    points = tsne_2d(np.random.default_rng(0).normal(size=(60, 8)), seed=0)
    assert points.shape == (60, 2)


def test_projection_figure(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    from morris_world_model.analysis import collect_positions
    from morris_world_model.plots import plot_projections

    positions = collect_positions(4, 60, 100, seed=0)
    rng = np.random.default_rng(0)
    panels = [(name, rng.normal(size=(len(positions), 2))) for name in "ab"]
    path = tmp_path / "maps.png"
    plot_projections(panels, positions, path, title="test")
    assert path.stat().st_size > 0
