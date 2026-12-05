"""Matches between two computer players, to measure playing strength."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .game import GameState, Player, apply_action, initial_state, winner
from .opponents import Opponent
from .session import MAX_PLIES

logger = logging.getLogger(__name__)


@dataclass
class Score:
    """Results from one player's point of view."""

    wins: int = 0
    draws: int = 0
    losses: int = 0

    def add(self, result: Player | None, side: Player) -> None:
        if result is None:
            self.draws += 1
        elif result is side:
            self.wins += 1
        else:
            self.losses += 1

    def __str__(self) -> str:
        return f"{self.wins} wins, {self.draws} draws, {self.losses} losses"


@dataclass
class MatchResult:
    total: Score = field(default_factory=Score)
    as_white: Score = field(default_factory=Score)
    as_black: Score = field(default_factory=Score)


def play_game(
    white: Opponent, black: Opponent, max_plies: int = MAX_PLIES
) -> Player | None:
    """Play one game; the winner, or ``None`` for a draw at the limit."""
    state: GameState = initial_state()
    for _ in range(max_plies):
        if winner(state) is not None:
            break
        player = white if state.to_move is Player.WHITE else black
        state = apply_action(state, player.choose(state))
    return winner(state)


def run_match(player: Opponent, opponent: Opponent, games: int) -> MatchResult:
    """``games`` games, ``player`` alternating between White and Black."""
    result = MatchResult()
    for game in range(games):
        side = Player.WHITE if game % 2 == 0 else Player.BLACK
        if side is Player.WHITE:
            outcome = play_game(player, opponent)
        else:
            outcome = play_game(opponent, player)
        result.total.add(outcome, side)
        by_side = result.as_white if side is Player.WHITE else result.as_black
        by_side.add(outcome, side)
        if (game + 1) % 10 == 0:
            logger.info("%d / %d games: %s", game + 1, games, result.total)
    logger.info(
        "%s against %s: %s (as White: %s; as Black: %s)",
        player.name,
        opponent.name,
        result.total,
        result.as_white,
        result.as_black,
    )
    return result
