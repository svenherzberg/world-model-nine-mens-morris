"""Teacher games: the alpha-beta engine plays against itself.

Random games teach the world model how moves change the board, but
they look nothing like real play, and their outcomes mostly reflect
who happened to have more stones. Games of the engine against itself
are closer to real play: mills are built and blocked, stones get
trapped. A few random moves at the start keep the games varied;
after that both sides play their best, so a game is not decided by a
random blunder.

The world model and the critic only *watch* these games. The engine
never plays on their behalf.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from functools import partial

import numpy as np

from .config import TeacherConfig
from .data import Step, Transitions, play_steps, transitions_from_games
from .engine import AlphaBetaOpponent
from .opponents import RandomOpening

logger = logging.getLogger(__name__)


def play_teacher_game(index: int, config: TeacherConfig) -> list[Step]:
    """Game number ``index``; the same index always gives the same game."""
    sequence = np.random.SeedSequence([config.seed, index])
    seeds = [int(seed) for seed in sequence.generate_state(4)]
    white = _teacher(config, engine_seed=seeds[0], opening_seed=seeds[1])
    black = _teacher(config, engine_seed=seeds[2], opening_seed=seeds[3])
    return play_steps(white, black, config.max_plies)


def _teacher(
    config: TeacherConfig, engine_seed: int, opening_seed: int
) -> RandomOpening:
    engine = AlphaBetaOpponent(config.depth, config.epsilon, engine_seed)
    return RandomOpening(engine, config.opening_moves, opening_seed)


def generate_teacher_games(config: TeacherConfig) -> Transitions:
    """``config.num_games`` engine games, spread over several processes.

    The result does not depend on the number of processes: every game
    has its own seed.
    """
    processes = config.processes or os.cpu_count() or 1
    play = partial(play_teacher_game, config=config)
    games: list[list[Step]] = []
    log_every = max(1, config.num_games // 10)

    def collect(game: list[Step]) -> None:
        games.append(game)
        if len(games) % log_every == 0:
            logger.info("played %d / %d games", len(games), config.num_games)

    if processes == 1:
        for index in range(config.num_games):
            collect(play(index))
    else:
        with multiprocessing.Pool(processes) as pool:
            for game in pool.imap(play, range(config.num_games), chunksize=8):
                collect(game)
    return transitions_from_games(games)
