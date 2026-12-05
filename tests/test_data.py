from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from morris_world_model.cli import main
from morris_world_model.data import (
    Outcome,
    concat_transitions,
    game_outcome,
    generate_transitions,
    load_transitions,
    outcome_examples,
    rollout_starts,
    save_transitions,
    split_by_game,
)
from morris_world_model.encoding import STATE_DIM, decode_state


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


def test_every_row_knows_how_its_game_ended() -> None:
    data = generate_transitions(num_games=8, max_plies=200, seed=0)
    for game in np.unique(data.game_ids):
        rows = np.flatnonzero(data.game_ids == game)
        assert len(set(data.outcomes[rows])) == 1
        final = decode_state(data.next_states[rows[-1]])
        assert game_outcome(final) == data.outcomes[rows[0]]


def test_concat_keeps_games_apart() -> None:
    first = generate_transitions(num_games=3, max_plies=30, seed=0)
    second = generate_transitions(num_games=4, max_plies=30, seed=1)
    both = concat_transitions([first, second])
    assert len(both) == len(first) + len(second)
    assert len(np.unique(both.game_ids)) == 7
    assert len(rollout_starts(both.game_ids, 2)) == len(both) - 7


def test_old_files_without_outcomes_are_rejected(tmp_path: Path) -> None:
    data = generate_transitions(num_games=2, max_plies=20, seed=0)
    path = tmp_path / "old.npz"
    np.savez_compressed(
        path,
        states=data.states,
        actions=data.actions,
        next_states=data.next_states,
        game_ids=data.game_ids,
    )
    with pytest.raises(ValueError, match="generate it again"):
        load_transitions(path)


def test_outcome_examples_add_the_final_positions() -> None:
    data = generate_transitions(num_games=12, max_plies=200, seed=3)
    examples = outcome_examples(data)
    decided = data.outcomes != Outcome.UNDECIDED
    decided_games = len(np.unique(data.game_ids[decided]))
    assert len(examples.white_score) == decided.sum() + decided_games
    assert set(np.unique(examples.white_score)) <= {0.0, 1.0}


def test_outcome_examples_can_count_draws_as_half() -> None:
    data = generate_transitions(num_games=12, max_plies=40, seed=3)
    examples = outcome_examples(data, draws=True)
    games = len(np.unique(data.game_ids))
    assert len(examples.white_score) == len(data) + games
    undecided = data.outcomes == Outcome.UNDECIDED
    assert undecided.any()  # 40 actions are too few to finish most games
    assert 0.5 in set(np.unique(examples.white_score))


def test_play_steps_stops_at_the_third_repetition() -> None:
    from morris_world_model.data import play_steps
    from morris_world_model.engine import AlphaBetaOpponent

    steps = play_steps(
        AlphaBetaOpponent(depth=1, seed=0),
        AlphaBetaOpponent(depth=1, seed=1),
        max_plies=2000,
    )
    seen: dict = {}
    for _, _, state in steps:
        seen[state] = seen.get(state, 0) + 1
    assert max(seen.values()) <= 3
    assert len(steps) < 2000
