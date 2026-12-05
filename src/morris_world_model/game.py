"""Rules of Nine Men's Morris.

The world model never sees this module. It is only used to generate
self-play games and, later, to list legal candidate moves for the
planner. The model has to learn the consequences of moves from the
recorded transitions alone.

Board layout and point numbering::

    0-----------1-----------2
    |           |           |
    |   3-------4-------5   |
    |   |       |       |   |
    |   |   6---7---8   |   |
    |   |   |       |   |   |
    9--10--11      12--13--14
    |   |   |       |   |   |
    |   |  15--16--17   |   |
    |   |       |       |   |
    |  18------19------20   |
    |           |           |
    21----------22----------23

A turn that closes a mill consists of two actions: the placement or
move itself, followed by a REMOVE action of the same player.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from itertools import pairwise

NUM_POINTS = 24
PIECES_PER_PLAYER = 9
MIN_PIECES = 3  # a player with fewer pieces has lost
FLYING_PIECES = 3  # a player with exactly this many pieces may fly
# The same position for the third time is a draw. Official rules vary;
# without this, engines can shuffle stones until the action limit.
DRAW_REPETITIONS = 3

EMPTY = 0

Mill = tuple[int, int, int]

MILLS: tuple[Mill, ...] = (
    # horizontal lines
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (9, 10, 11),
    (12, 13, 14),
    (15, 16, 17),
    (18, 19, 20),
    (21, 22, 23),
    # vertical lines
    (0, 9, 21),
    (3, 10, 18),
    (6, 11, 15),
    (1, 4, 7),
    (16, 19, 22),
    (8, 12, 17),
    (5, 13, 20),
    (2, 14, 23),
)


def _build_adjacency() -> tuple[tuple[int, ...], ...]:
    """Neighbouring points are consecutive points on a line."""
    neighbours: list[set[int]] = [set() for _ in range(NUM_POINTS)]
    for mill in MILLS:
        for a, b in pairwise(mill):
            neighbours[a].add(b)
            neighbours[b].add(a)
    return tuple(tuple(sorted(points)) for points in neighbours)


ADJACENT: tuple[tuple[int, ...], ...] = _build_adjacency()

MILLS_THROUGH: tuple[tuple[Mill, ...], ...] = tuple(
    tuple(mill for mill in MILLS if point in mill)
    for point in range(NUM_POINTS)
)


class Player(IntEnum):
    """The two players; the values double as board cell values."""

    WHITE = 1
    BLACK = 2

    @property
    def opponent(self) -> Player:
        return Player.BLACK if self is Player.WHITE else Player.WHITE


class ActionKind(IntEnum):
    PLACE = 0
    MOVE = 1
    REMOVE = 2


@dataclass(frozen=True)
class Action:
    """A single decision of the player to move.

    ``target`` is the point a piece is placed on, moved to or removed
    from. ``origin`` is only set for MOVE actions.
    """

    kind: ActionKind
    target: int
    origin: int | None = None


@dataclass(frozen=True)
class GameState:
    """Everything needed to continue a game from this position."""

    board: tuple[int, ...]  # one of EMPTY, WHITE, BLACK per point
    to_move: Player
    in_hand: tuple[int, int]  # pieces not yet placed: (white, black)
    must_remove: bool = False  # to_move just closed a mill

    def hand(self, player: Player) -> int:
        return self.in_hand[player - 1]

    def points_of(self, player: Player) -> list[int]:
        return [
            point for point, cell in enumerate(self.board) if cell == player
        ]

    def empty_points(self) -> list[int]:
        return [
            point for point, cell in enumerate(self.board) if cell == EMPTY
        ]


def initial_state() -> GameState:
    return GameState(
        board=(EMPTY,) * NUM_POINTS,
        to_move=Player.WHITE,
        in_hand=(PIECES_PER_PLAYER, PIECES_PER_PLAYER),
    )


def forms_mill(board: tuple[int, ...], point: int, player: Player) -> bool:
    """Whether the piece of ``player`` on ``point`` is part of a mill."""
    return any(
        all(board[p] == player for p in mill) for mill in MILLS_THROUGH[point]
    )


def removable_points(board: tuple[int, ...], player: Player) -> list[int]:
    """Points from which a piece of ``player`` may be removed.

    Pieces inside a mill are protected, unless all pieces are.
    """
    pieces = [point for point, cell in enumerate(board) if cell == player]
    unprotected = [p for p in pieces if not forms_mill(board, p, player)]
    return unprotected or pieces


def piece_count(state: GameState, player: Player) -> int:
    """Pieces on the board plus pieces still in hand."""
    return len(state.points_of(player)) + state.hand(player)


def legal_actions(state: GameState) -> list[Action]:
    player = state.to_move

    if state.must_remove:
        return [
            Action(ActionKind.REMOVE, point)
            for point in removable_points(state.board, player.opponent)
        ]

    empty = state.empty_points()
    if state.hand(player) > 0:
        return [Action(ActionKind.PLACE, point) for point in empty]

    own = state.points_of(player)
    flying = len(own) == FLYING_PIECES
    actions: list[Action] = []
    for origin in own:
        if flying:
            targets = empty
        else:
            targets = [p for p in ADJACENT[origin] if state.board[p] == EMPTY]
        actions.extend(
            Action(ActionKind.MOVE, target, origin) for target in targets
        )
    return actions


def apply_action(state: GameState, action: Action) -> GameState:
    """Return the state after ``action``. ``state`` is left unchanged.

    The action is assumed to be legal, see :func:`legal_actions`.
    """
    player = state.to_move
    board = list(state.board)

    if action.kind is ActionKind.REMOVE:
        board[action.target] = EMPTY
        return GameState(tuple(board), player.opponent, state.in_hand)

    in_hand = state.in_hand
    if action.kind is ActionKind.PLACE:
        in_hand = _take_from_hand(in_hand, player)
    else:
        assert action.origin is not None, "MOVE needs an origin"
        board[action.origin] = EMPTY
    board[action.target] = player

    new_board = tuple(board)
    opponent_on_board = player.opponent in new_board
    closed_mill = (
        forms_mill(new_board, action.target, player) and opponent_on_board
    )
    next_player = player if closed_mill else player.opponent
    return GameState(new_board, next_player, in_hand, closed_mill)


def winner(state: GameState) -> Player | None:
    """The winner, or ``None`` while the game is still running."""
    for player in Player:
        if piece_count(state, player) < MIN_PIECES:
            return player.opponent
    if not legal_actions(state):
        return state.to_move.opponent
    return None


def _take_from_hand(
    in_hand: tuple[int, int], player: Player
) -> tuple[int, int]:
    white, black = in_hand
    if player is Player.WHITE:
        return white - 1, black
    return white, black - 1
