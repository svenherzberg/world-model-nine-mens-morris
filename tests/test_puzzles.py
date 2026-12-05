from __future__ import annotations

import numpy as np
import pytest

from morris_world_model.game import Action, ActionKind, initial_state
from morris_world_model.puzzles import execute, random_puzzle, solves


def test_known_solution_reaches_the_goal() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        puzzle = random_puzzle(rng, horizon=3, max_opening_plies=60)
        assert len(puzzle.solution) == 3
        assert solves(puzzle, puzzle.solution)
        assert puzzle.goal != puzzle.start


def test_wrong_sequence_does_not_solve() -> None:
    rng = np.random.default_rng(0)
    puzzle = random_puzzle(rng, horizon=2, max_opening_plies=0)
    assert not solves(puzzle, puzzle.solution[:1])


def test_execute_rejects_illegal_actions() -> None:
    state = execute(initial_state(), [Action(ActionKind.PLACE, 0)])
    with pytest.raises(ValueError):
        execute(state, [Action(ActionKind.PLACE, 0)])
