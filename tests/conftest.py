"""Shared helpers for the tests."""

from __future__ import annotations

from morris_world_model.game import (
    EMPTY,
    NUM_POINTS,
    GameState,
    Player,
)


def make_state(
    white: list[int],
    black: list[int],
    to_move: Player = Player.WHITE,
    in_hand: tuple[int, int] = (0, 0),
    must_remove: bool = False,
) -> GameState:
    """Build a position from the points occupied by each player."""
    board = [EMPTY] * NUM_POINTS
    for point in white:
        board[point] = Player.WHITE
    for point in black:
        board[point] = Player.BLACK
    return GameState(tuple(board), to_move, in_hand, must_remove)
