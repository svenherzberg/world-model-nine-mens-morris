from __future__ import annotations

import numpy as np

from morris_world_model.config import TeacherConfig
from morris_world_model.data import Outcome
from morris_world_model.teacher import (
    generate_teacher_games,
    play_teacher_game,
)

QUICK = TeacherConfig(num_games=4, depth=1, epsilon=0.2, processes=1)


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
        TeacherConfig(num_games=4, depth=1, epsilon=0.2, processes=2)
    )
    np.testing.assert_array_equal(single.actions, parallel.actions)
    np.testing.assert_array_equal(single.outcomes, parallel.outcomes)
