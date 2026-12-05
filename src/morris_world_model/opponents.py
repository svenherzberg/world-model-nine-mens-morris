"""Computer opponents for a game against a human."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .game import Action, GameState, legal_actions


class Opponent(Protocol):
    name: str

    def choose(self, state: GameState) -> Action:
        """The action to play in ``state``, where it is this side's turn."""
        ...


class RandomOpponent:
    """Plays a uniformly random legal action: the baseline."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)

    def choose(self, state: GameState) -> Action:
        actions = legal_actions(state)
        return actions[self._rng.integers(len(actions))]
