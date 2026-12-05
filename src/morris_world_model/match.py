"""Matches between two computer players, to measure playing strength."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from .data import play_steps
from .game import Action, GameState, Player, initial_state, winner
from .opponents import Opponent
from .referee import Referee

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

    @property
    def points(self) -> float:
        """Share of the possible points: a win is 1, a draw is a half."""
        games = self.wins + self.draws + self.losses
        return (self.wins + self.draws / 2) / games if games else 0.0

    def __str__(self) -> str:
        return (
            f"{self.wins} wins, {self.draws} draws, {self.losses} losses "
            f"({100 * self.points:.0f}% of the points)"
        )


@dataclass
class MatchResult:
    total: Score = field(default_factory=Score)
    as_white: Score = field(default_factory=Score)
    as_black: Score = field(default_factory=Score)
    game_lengths: list[int] = field(default_factory=list)  # actions
    move_seconds: list[float] = field(default_factory=list)  # the player's


class _Timed:
    """Wraps a player and records how long each of its choices takes."""

    def __init__(self, player: Opponent, seconds: list[float]):
        self.player = player
        self.name = player.name
        self._seconds = seconds

    def choose(
        self, state: GameState, referee: Referee | None = None
    ) -> Action:
        start = time.perf_counter()
        action = self.player.choose(state, referee)
        self._seconds.append(time.perf_counter() - start)
        return action


def play_game(white: Opponent, black: Opponent) -> Player | None:
    """Play one game; the winner, or ``None`` for a draw."""
    return _play(white, black)[0]


def run_match(player: Opponent, opponent: Opponent, games: int) -> MatchResult:
    """``games`` games, ``player`` alternating between White and Black."""
    result = MatchResult()
    timed = _Timed(player, result.move_seconds)
    for game in range(games):
        side = Player.WHITE if game % 2 == 0 else Player.BLACK
        if side is Player.WHITE:
            outcome, length = _play(timed, opponent)
        else:
            outcome, length = _play(opponent, timed)
        result.game_lengths.append(length)
        result.total.add(outcome, side)
        by_side = result.as_white if side is Player.WHITE else result.as_black
        by_side.add(outcome, side)
        if (game + 1) % 10 == 0:
            logger.info("%d / %d games: %s", game + 1, games, result.total)
    _log_summary(player, opponent, result)
    return result


def _play(white: Opponent, black: Opponent) -> tuple[Player | None, int]:
    """Winner (``None``: draw) and length of a game played to the end."""
    steps = play_steps(white, black)
    final = steps[-1][2] if steps else initial_state()
    return winner(final), len(steps)


def _log_summary(
    player: Opponent, opponent: Opponent, result: MatchResult
) -> None:
    logger.info(
        "%s against %s: %s (as White: %s; as Black: %s)",
        player.name,
        opponent.name,
        result.total,
        result.as_white,
        result.as_black,
    )
    lengths = np.asarray(result.game_lengths)
    seconds = np.asarray(result.move_seconds)
    logger.info(
        "games: %.0f actions on average (%d to %d); %s: %.3f s per move "
        "on average, %.3f s at most",
        lengths.mean(),
        lengths.min(),
        lengths.max(),
        player.name,
        seconds.mean() if len(seconds) else 0.0,
        seconds.max() if len(seconds) else 0.0,
    )
