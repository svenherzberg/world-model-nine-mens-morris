"""The referee: plays actions and decides when a game is over.

A win can be read off the position (see :func:`game.winner`). A draw
cannot: it depends on how the game got there. The official rules
know two draws:

* the same position comes up for the third time,
* 50 moves in a row without a mill, where a move is one turn of
  each side, so 100 turns.

The referee remembers just enough of the game to call both. Players
may ask it, like a player at a tournament asks the arbiter; the world
model never sees it.
"""

from __future__ import annotations

from collections import Counter
from enum import Enum

from .game import (
    Action,
    ActionKind,
    GameState,
    Player,
    apply_action,
    initial_state,
    winner,
)

DRAW_REPETITIONS = 3
MOVES_WITHOUT_MILL = 50
TURNS_WITHOUT_MILL = 2 * MOVES_WITHOUT_MILL


class DrawReason(str, Enum):
    REPETITION = "repetition"
    NO_MILL = "no-mill"


class Referee:
    """The current position plus what the draw rules need to know."""

    def __init__(self, state: GameState | None = None):
        self.state = initial_state() if state is None else state
        # How often each position has come up, the current one included.
        self.seen: Counter[GameState] = Counter([self.state])
        # Turns since the last mill; a turn that closes one resets it.
        self.turns_without_mill = 0
        self._undo: list[tuple[GameState, int]] = []

    def play(self, action: Action) -> GameState:
        """Apply a legal ``action``; returns the new position."""
        self._undo.append((self.state, self.turns_without_mill))
        self.state = apply_action(self.state, action)
        if action.kind is ActionKind.REMOVE:
            self.turns_without_mill = 0  # the turn closed a mill
        elif not self.state.must_remove:
            self.turns_without_mill += 1  # a turn without a mill
        self.seen[self.state] += 1
        return self.state

    def undo(self) -> None:
        """Take back the last action, for searching ahead."""
        if self.seen[self.state] == 1:
            del self.seen[self.state]
        else:
            self.seen[self.state] -= 1
        self.state, self.turns_without_mill = self._undo.pop()

    def copy(self) -> Referee:
        """An independent referee for the same game, without undo."""
        twin = Referee(self.state)
        twin.seen = self.seen.copy()
        twin.turns_without_mill = self.turns_without_mill
        return twin

    def moves_again(self, action: Action) -> bool:
        """Whether the player is still to move after ``action``.

        That is the case when the action closes a mill: a stone of the
        opponent is to be removed next. Nothing is changed.
        """
        return apply_action(self.state, action).must_remove

    def winner(self) -> Player | None:
        return winner(self.state)

    def draw_reason(self) -> DrawReason | None:
        """Why the game is drawn, or ``None`` if it is not."""
        if self.winner() is not None:
            return None
        if self.seen[self.state] >= DRAW_REPETITIONS:
            return DrawReason.REPETITION
        if self.turns_without_mill >= TURNS_WITHOUT_MILL:
            return DrawReason.NO_MILL
        return None

    def is_over(self) -> bool:
        return self.winner() is not None or self.draw_reason() is not None
