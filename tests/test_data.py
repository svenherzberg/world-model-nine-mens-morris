from __future__ import annotations

from pathlib import Path

import numpy as np

from morris_world_model.cli import main
from morris_world_model.data import (
    generate_transitions,
    load_transitions,
    rollout_starts,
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


def test_rollout_windows_stay_inside_one_game() -> None:
    data = generate_transitions(num_games=4, max_plies=30, seed=0)
    steps = 3
    starts = rollout_starts(data.game_ids, steps)
    assert len(starts) == len(data) - 4 * (steps - 1)
    for first in starts:
        rows = range(first, first + steps)
        assert len({data.game_ids[row] for row in rows}) == 1
        for row in rows[:-1]:
            # each step starts where the previous one ended
            np.testing.assert_array_equal(
                data.next_states[row], data.states[row + 1]
            )


def test_rollout_windows_after_split() -> None:
    data = generate_transitions(num_games=6, max_plies=30, seed=0)
    train, _ = split_by_game(data, val_fraction=0.5, seed=0)
    for first in rollout_starts(train.game_ids, 2):
        np.testing.assert_array_equal(
            train.next_states[first], train.states[first + 1]
        )


def test_rollout_windows_longer_than_data() -> None:
    data = generate_transitions(num_games=1, max_plies=5, seed=0)
    assert len(rollout_starts(data.game_ids, 10)) == 0
