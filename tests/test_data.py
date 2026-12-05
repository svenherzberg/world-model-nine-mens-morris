from __future__ import annotations

from pathlib import Path

import numpy as np

from morris_world_model.cli import main
from morris_world_model.data import (
    generate_transitions,
    load_transitions,
    save_transitions,
    split_by_game,
)
from morris_world_model.encoding import STATE_DIM


def test_generated_transitions_have_consistent_shapes() -> None:
    data = generate_transitions(num_games=5, max_plies=60, seed=0)
    n = len(data)
    assert n > 0
    assert data.states.shape == (n, STATE_DIM)
    assert data.next_states.shape == (n, STATE_DIM)
    assert data.actions.shape == (n,)
    assert data.game_ids.shape == (n,)


def test_split_keeps_games_whole() -> None:
    data = generate_transitions(num_games=10, max_plies=40, seed=0)
    train, val = split_by_game(data, val_fraction=0.2, seed=0)
    assert len(train) + len(val) == len(data)
    assert not set(train.game_ids) & set(val.game_ids)
    assert len(np.unique(val.game_ids)) == 2


def test_save_and_load(tmp_path: Path) -> None:
    data = generate_transitions(num_games=3, max_plies=40, seed=0)
    path = tmp_path / "transitions.npz"
    save_transitions(data, path)
    loaded = load_transitions(path)
    np.testing.assert_array_equal(loaded.states, data.states)
    np.testing.assert_array_equal(loaded.actions, data.actions)
    np.testing.assert_array_equal(loaded.next_states, data.next_states)
    np.testing.assert_array_equal(loaded.game_ids, data.game_ids)


def test_cli_generate(tmp_path: Path) -> None:
    path = tmp_path / "data.npz"
    main(["generate", "--games", "3", "--max-plies", "40", "--out", str(path)])
    assert len(load_transitions(path)) > 0
