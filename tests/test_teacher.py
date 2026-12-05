from __future__ import annotations

import numpy as np

from morris_world_model.config import TeacherConfig
from morris_world_model.data import Outcome
from morris_world_model.teacher import (
    generate_teacher_games,
    play_teacher_game,
)

QUICK = TeacherConfig(num_games=4, depth=1, processes=1)


def test_same_index_same_game() -> None:
    first = play_teacher_game(3, QUICK)
    second = play_teacher_game(3, QUICK)
    assert [step[1] for step in first] == [step[1] for step in second]
    other = play_teacher_game(4, QUICK)
    assert [step[1] for step in first] != [step[1] for step in other]


def test_teacher_games_are_mostly_decided() -> None:
    data = generate_teacher_games(QUICK)
    games = np.unique(data.game_ids)
    decided = np.unique(data.game_ids[data.outcomes != Outcome.UNDECIDED])
    assert len(games) == 4
    assert len(decided) >= 3


def test_result_does_not_depend_on_processes() -> None:
    single = generate_teacher_games(QUICK)
    parallel = generate_teacher_games(
        TeacherConfig(num_games=4, depth=1, processes=2)
    )
    np.testing.assert_array_equal(single.actions, parallel.actions)
    np.testing.assert_array_equal(single.outcomes, parallel.outcomes)


def test_random_opening_hands_over_to_the_player() -> None:
    from morris_world_model.engine import AlphaBetaOpponent
    from morris_world_model.game import initial_state
    from morris_world_model.opponents import RandomOpening

    engine = AlphaBetaOpponent(depth=1, seed=0)
    opening = RandomOpening(engine, moves=2, seed=0)
    first_moves = {
        RandomOpening(engine, 2, seed=s).choose(initial_state())
        for s in range(10)
    }
    assert len(first_moves) > 1  # random at the start
    for _ in range(2):
        opening.choose(initial_state())
    assert opening.choose(initial_state()) in {
        engine.choose(initial_state()) for _ in range(30)
    }
