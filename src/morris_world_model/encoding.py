"""Conversion between game objects and the numbers the network sees.

State features (``STATE_DIM`` floats):

* 24 x 3 one-hot board: empty / white / black per point
* side to move: 0 = white, 1 = black
* pieces in hand for white and black, scaled to [0, 1]
* must-remove flag: the player to move has just closed a mill

The board alone is not enough: the same board can have different
successors depending on who is to move, how many pieces are still in
hand and whether a piece must be removed next.

Action ids (``NUM_ACTIONS`` in total) include the player who acts:

* ``0 .. 23``: place a piece on a point
* ``24 .. 599``: move a piece, ``24 + origin * 24 + target``
* ``600 .. 623``: remove an opponent piece from a point
* ``+ 624`` if Black acts

"White places on 4" and "Black places on 4" are different actions. If
the player were left out, the predictor would have to remember whose
turn it is from its own imagined latents, which fails after a few
imagined moves: it then mixes up which colour went where.
"""

from __future__ import annotations

import numpy as np

from .game import (
    NUM_POINTS,
    PIECES_PER_PLAYER,
    Action,
    ActionKind,
    GameState,
    Player,
)

NUM_CELL_VALUES = 3  # empty, white, black

_BOARD_FEATURES = NUM_POINTS * NUM_CELL_VALUES
_TO_MOVE = _BOARD_FEATURES
_WHITE_HAND = _BOARD_FEATURES + 1
_BLACK_HAND = _BOARD_FEATURES + 2
_MUST_REMOVE = _BOARD_FEATURES + 3
STATE_DIM = _BOARD_FEATURES + 4

_MOVE_OFFSET = NUM_POINTS
_REMOVE_OFFSET = _MOVE_OFFSET + NUM_POINTS * NUM_POINTS
_ACTIONS_PER_PLAYER = _REMOVE_OFFSET + NUM_POINTS
NUM_ACTIONS = 2 * _ACTIONS_PER_PLAYER


def encode_state(state: GameState) -> np.ndarray:
    features = np.zeros(STATE_DIM, dtype=np.float32)
    board = np.asarray(state.board)
    features[np.arange(NUM_POINTS) * NUM_CELL_VALUES + board] = 1.0
    features[_TO_MOVE] = float(state.to_move is Player.BLACK)
    features[_WHITE_HAND] = state.hand(Player.WHITE) / PIECES_PER_PLAYER
    features[_BLACK_HAND] = state.hand(Player.BLACK) / PIECES_PER_PLAYER
    features[_MUST_REMOVE] = float(state.must_remove)
    return features


def decode_state(features: np.ndarray) -> GameState:
    """Inverse of :func:`encode_state`."""
    one_hot = features[:_BOARD_FEATURES].reshape(NUM_POINTS, NUM_CELL_VALUES)
    board = tuple(int(cell) for cell in one_hot.argmax(axis=1))
    to_move = Player.BLACK if features[_TO_MOVE] > 0.5 else Player.WHITE
    in_hand = (
        _unscale_hand(features[_WHITE_HAND]),
        _unscale_hand(features[_BLACK_HAND]),
    )
    must_remove = bool(features[_MUST_REMOVE] > 0.5)
    return GameState(board, to_move, in_hand, must_remove)


def action_to_id(action: Action, player: Player) -> int:
    """Id of ``action`` played by ``player``."""
    return _player_offset(player) + _action_index(action)


def id_to_action(action_id: int) -> tuple[Action, Player]:
    if not 0 <= action_id < NUM_ACTIONS:
        raise ValueError(f"action id out of range: {action_id}")
    player_index, index = divmod(action_id, _ACTIONS_PER_PLAYER)
    player = Player.WHITE if player_index == 0 else Player.BLACK
    if index < _MOVE_OFFSET:
        return Action(ActionKind.PLACE, index), player
    if index < _REMOVE_OFFSET:
        origin, target = divmod(index - _MOVE_OFFSET, NUM_POINTS)
        return Action(ActionKind.MOVE, target, origin), player
    return Action(ActionKind.REMOVE, index - _REMOVE_OFFSET), player


def _action_index(action: Action) -> int:
    """Position of ``action`` among the actions of one player."""
    if action.kind is ActionKind.PLACE:
        return action.target
    if action.kind is ActionKind.MOVE:
        assert action.origin is not None, "MOVE needs an origin"
        return _MOVE_OFFSET + action.origin * NUM_POINTS + action.target
    return _REMOVE_OFFSET + action.target


def _player_offset(player: Player) -> int:
    return 0 if player is Player.WHITE else _ACTIONS_PER_PLAYER


def _unscale_hand(value: float) -> int:
    return int(round(float(value) * PIECES_PER_PLAYER))
