"""A classic Nine Men's Morris engine: alpha-beta search with a
hand-written evaluation.

The engine is a **teacher and a benchmark**, never a player on the
world model's behalf. It generates better games than random moves to
learn from, and it gives opponents of increasing strength (search depth
1, 2, 3, ...) to measure the world model against.

Unlike the world model, it knows the rules exactly and computes every
successor; its knowledge of what is good comes from the hand-written
evaluation below, not from learning.
"""

from __future__ import annotations

import numpy as np

from .game import (
    ADJACENT,
    EMPTY,
    FLYING_PIECES,
    MILLS,
    MIN_PIECES,
    Action,
    ActionKind,
    GameState,
    Player,
    apply_action,
    legal_actions,
    piece_count,
)
from .referee import Referee

# Evaluation weights, from White's point of view per feature difference.
MATERIAL = 10.0  # a piece on the board or in hand
MILL = 2.0  # a closed mill: can be opened and closed again
THREAT = 2.0  # two in a line with the third point empty
MOBILITY = 0.5  # a free neighbouring point of one's own piece

WIN = 1000.0  # beats any evaluation; earlier wins score higher


def evaluate(state: GameState) -> float:
    """Hand-written score of a position: positive is good for White."""
    return _side_score(state, Player.WHITE) - _side_score(state, Player.BLACK)


class AlphaBetaOpponent:
    """Searches ``depth`` actions ahead and plays the best one.

    ``epsilon`` is the share of random moves, used to make teacher games
    varied; 0 gives the plain engine. Equally good moves are chosen at
    random either way.
    """

    def __init__(
        self, depth: int, epsilon: float = 0.0, seed: int | None = None
    ):
        self.depth = depth
        self.epsilon = epsilon
        self.name = f"alpha-beta depth {depth}"
        self._rng = np.random.default_rng(seed)

    def choose(
        self, state: GameState, referee: Referee | None = None
    ) -> Action:
        """The engine ignores the referee: it knows no draw rules.

        So it stays the same yardstick it was before they existed.
        """
        actions = legal_actions(state)
        if self._rng.random() < self.epsilon:
            return actions[self._rng.integers(len(actions))]

        sign = 1.0 if state.to_move is Player.WHITE else -1.0
        scores = [
            sign * _search(apply_action(state, action), self.depth - 1)
            for action in actions
        ]
        best = max(scores)
        candidates = [
            a for a, s in zip(actions, scores, strict=True) if s == best
        ]
        return candidates[self._rng.integers(len(candidates))]


def _search(
    state: GameState,
    depth: int,
    alpha: float = -float("inf"),
    beta: float = float("inf"),
) -> float:
    """Minimax with alpha-beta pruning; the value is White's view.

    White maximises, Black minimises. After a mill the same player acts
    again (the removal), so the side is taken from the state, not from
    the depth. A pending removal is always searched, even at depth 0,
    so a capture is never cut off half-way.
    """
    decided = _decided(state)
    if decided is not None:
        return decided * (WIN + depth)
    if depth <= 0 and not state.must_remove:
        return evaluate(state)

    actions = legal_actions(state)
    if not actions:  # blocked: the side to move loses
        return (-1.0 if state.to_move is Player.WHITE else 1.0) * (WIN + depth)

    maximise = state.to_move is Player.WHITE
    best = -float("inf") if maximise else float("inf")
    for action in _ordered(actions):
        value = _search(apply_action(state, action), depth - 1, alpha, beta)
        if maximise:
            best = max(best, value)
            alpha = max(alpha, value)
        else:
            best = min(best, value)
            beta = min(beta, value)
        if alpha >= beta:
            break
    return best


def _decided(state: GameState) -> float | None:
    """+1 if White has won, -1 if Black has, None while undecided.

    Cheap checks only: too few pieces, or the side to move cannot move
    at all. The full rule (no legal action) is checked in the search.
    """
    for player in Player:
        if piece_count(state, player) < MIN_PIECES:
            return -1.0 if player is Player.WHITE else 1.0
    player = state.to_move
    if _is_moving(state, player) and _mobility(state, player) == 0:
        return -1.0 if player is Player.WHITE else 1.0
    return None


def _side_score(state: GameState, player: Player) -> float:
    board = state.board
    mills = threats = 0
    for mill in MILLS:
        own = sum(board[p] == player for p in mill)
        empty = sum(board[p] == EMPTY for p in mill)
        if own == 3:
            mills += 1
        elif own == 2 and empty == 1:
            threats += 1
    return (
        MATERIAL * piece_count(state, player)
        + MILL * mills
        + THREAT * threats
        + MOBILITY * _mobility(state, player)
    )


def _mobility(state: GameState, player: Player) -> int:
    """Free neighbouring points of ``player``'s pieces."""
    board = state.board
    return sum(
        board[neighbour] == EMPTY
        for point, cell in enumerate(board)
        if cell == player
        for neighbour in ADJACENT[point]
    )


def _is_moving(state: GameState, player: Player) -> bool:
    """In the moving phase and not allowed to fly."""
    return (
        state.hand(player) == 0
        and len(state.points_of(player)) > FLYING_PIECES
        and not state.must_remove
    )


def _ordered(actions: list[Action]) -> list[Action]:
    """Removals first: they change the score most, so pruning is better."""
    return sorted(actions, key=lambda a: a.kind is not ActionKind.REMOVE)
