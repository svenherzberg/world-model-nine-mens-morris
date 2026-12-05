"""Computer opponents for a game against a human."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .game import Action, GameState, legal_actions
from .referee import Referee


class Opponent(Protocol):
    name: str

    def choose(
        self, state: GameState, referee: Referee | None = None
    ) -> Action:
        """The action to play in ``state``, where it is this side's turn.

        ``referee`` knows the game so far, for players that care about
        draws. Players must not change it.
        """
        ...


class RandomOpponent:
    """Plays a uniformly random legal action: the baseline."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)

    def choose(
        self, state: GameState, referee: Referee | None = None
    ) -> Action:
        actions = legal_actions(state)
        return actions[self._rng.integers(len(actions))]


class RandomOpening:
    """Random legal moves for the first ``moves`` actions, then ``player``.

    Makes games varied without random blunders later on, which would
    decide games for reasons a learner cannot see in the positions.
    """

    def __init__(self, player: Opponent, moves: int, seed: int | None = None):
        self.player = player
        self.moves = moves
        self.name = player.name
        self._random = RandomOpponent(seed)
        self._played = 0

    def choose(
        self, state: GameState, referee: Referee | None = None
    ) -> Action:
        self._played += 1
        if self._played <= self.moves:
            return self._random.choose(state)
        return self.player.choose(state, referee)
