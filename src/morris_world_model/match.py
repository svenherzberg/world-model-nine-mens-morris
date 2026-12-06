"""Matches between two computer players, to measure playing strength."""

from __future__ import annotations

import hashlib
import logging
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from .data import play_steps
from .game import Action, GameState, Player, initial_state, winner
from .opponents import Opponent, RandomOpening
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
    # One fingerprint per game: how many of the games really differ.
    game_keys: list[str] = field(default_factory=list)

    @property
    def distinct_games(self) -> int:
        return len(set(self.game_keys))


# Makes the player for game number n; must be picklable (a module-level
# function or a functools.partial of one) to run games in parallel.
PlayerFactory = Callable[[int], Opponent]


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


def run_match(
    make_player: PlayerFactory,
    make_opponent: PlayerFactory,
    games: int,
    processes: int = 1,
    opening_moves: int = 0,
) -> MatchResult:
    """``games`` games, the player alternating between White and Black.

    Every game gets fresh players. ``processes``: games played in
    parallel, 0 = one per CPU core. ``opening_moves``: random actions
    per side at the start, so that games differ; game number n always
    gets the same opening, so two players can be compared on the same
    openings.
    """
    result = MatchResult()
    play = partial(_play_one, make_player, make_opponent, opening_moves)
    names = ("", "")
    for game, (outcome, length, seconds, key, game_names) in enumerate(
        _map(play, range(games), processes)
    ):
        names = game_names
        side = Player.WHITE if game % 2 == 0 else Player.BLACK
        result.game_lengths.append(length)
        result.game_keys.append(key)
        result.move_seconds.extend(seconds)
        result.total.add(outcome, side)
        by_side = result.as_white if side is Player.WHITE else result.as_black
        by_side.add(outcome, side)
        if (game + 1) % 10 == 0:
            logger.info("%d / %d games: %s", game + 1, games, result.total)
    _log_summary(*names, result)
    return result


def _play_one(
    make_player: PlayerFactory,
    make_opponent: PlayerFactory,
    opening_moves: int,
    game: int,
) -> tuple[Player | None, int, list[float], str, tuple[str, str]]:
    """Game number ``game``: the player is White in even games."""
    seconds: list[float] = []
    player: Opponent = _Timed(make_player(game), seconds)
    opponent = make_opponent(game)
    names = (player.name, opponent.name)
    if opening_moves:
        sequence = np.random.SeedSequence([game, opening_moves])
        seeds = [int(s) for s in sequence.generate_state(2)]
        player = RandomOpening(player, opening_moves, seeds[0])
        opponent = RandomOpening(opponent, opening_moves, seeds[1])
    if game % 2 == 0:
        outcome, length, key = _play(player, opponent)
    else:
        outcome, length, key = _play(opponent, player)
    return outcome, length, seconds, key, names


def _map(
    play: Callable[[int], tuple], games: Iterable[int], processes: int
) -> Iterator[tuple]:
    """``play`` for every game, in order; in parallel if asked to."""
    processes = processes or os.cpu_count() or 1
    if processes == 1:
        yield from map(play, games)
        return
    with multiprocessing.Pool(processes) as pool:
        yield from pool.imap(play, games)


def _play(white: Opponent, black: Opponent) -> tuple[Player | None, int, str]:
    """Winner (``None``: draw), length and fingerprint of a game."""
    steps = play_steps(white, black)
    final = steps[-1][2] if steps else initial_state()
    moves = ";".join(
        f"{action.kind.value},{action.origin},{action.target}"
        for _, action, _ in steps
    )
    key = hashlib.sha1(moves.encode()).hexdigest()
    return winner(final), len(steps), key


def _log_summary(player: str, opponent: str, result: MatchResult) -> None:
    logger.info(
        "%s against %s: %s (as White: %s; as Black: %s)",
        player,
        opponent,
        result.total,
        result.as_white,
        result.as_black,
    )
    lengths = np.asarray(result.game_lengths)
    seconds = np.asarray(result.move_seconds)
    logger.info("%d distinct games of %d", result.distinct_games, len(lengths))
    logger.info(
        "games: %.0f actions on average (%d to %d); %s: %.3f s per move "
        "on average, %.3f s at most",
        lengths.mean(),
        lengths.min(),
        lengths.max(),
        player,
        seconds.mean() if len(seconds) else 0.0,
        seconds.max() if len(seconds) else 0.0,
    )
