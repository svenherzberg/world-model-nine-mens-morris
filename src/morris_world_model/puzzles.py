"""Planning puzzles: get from a start position to a goal position.

A puzzle is made by playing a few random moves from a random position.
Those moves are one known solution; any other sequence of moves that
reaches exactly the goal position counts as a solution, too.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .data import play_random_game
from .game import (
    Action,
    GameState,
    apply_action,
    initial_state,
    legal_actions,
    winner,
)

_MAX_ATTEMPTS = 1000


@dataclass(frozen=True)
class Puzzle:
    start: GameState
    goal: GameState
    solution: tuple[Action, ...]  # one sequence that reaches the goal


def random_puzzle(
    rng: np.random.Generator, horizon: int, max_opening_plies: int
) -> Puzzle:
    """A puzzle whose goal is ``horizon`` actions away from the start."""
    for _ in range(_MAX_ATTEMPTS):
        start = _random_position(rng, max_opening_plies)
        solution = _random_actions(rng, start, horizon)
        if len(solution) == horizon:
            return Puzzle(start, execute(start, solution), tuple(solution))
    raise RuntimeError("could not build a puzzle, try a smaller horizon")


def execute(state: GameState, actions: Iterable[Action]) -> GameState:
    """Play ``actions`` with the rules engine; reject illegal ones."""
    for action in actions:
        if action not in legal_actions(state):
            raise ValueError(f"illegal action: {action}")
        state = apply_action(state, action)
    return state


def solves(puzzle: Puzzle, actions: Iterable[Action]) -> bool:
    return execute(puzzle.start, actions) == puzzle.goal


def _random_position(
    rng: np.random.Generator, max_opening_plies: int
) -> GameState:
    plies = int(rng.integers(max_opening_plies + 1))
    steps = play_random_game(rng, plies)
    return steps[-1][2] if steps else initial_state()


def _random_actions(
    rng: np.random.Generator, state: GameState, count: int
) -> list[Action]:
    """Up to ``count`` random legal actions; fewer if the game ends."""
    actions: list[Action] = []
    for _ in range(count):
        if winner(state) is not None:
            break
        legal = legal_actions(state)
        action = legal[rng.integers(len(legal))]
        actions.append(action)
        state = apply_action(state, action)
    return actions
