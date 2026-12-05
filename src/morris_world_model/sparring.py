"""Sparring: the model plays, and its critic learns from the results.

LeCun's advice for agents with a world model: plan instead of
learning a policy by trial and error, and use experience only to
correct the world model or the critic where planning did not lead
where it predicted. Sparring does the second. The model plays games
with its normal search, against the engine or against itself. Their
results become training data for the critic, which is retrained on
them: positions it judged wrongly get the correct outcome.

What the model learns is still only "how do games from here end";
the engine's evaluation is never seen, and the move choice remains
planning. A few random moves at the start keep the games varied.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .config import SparringConfig
from .data import Step, Transitions, play_steps, transitions_from_games
from .opponents import Opponent, RandomOpening

if TYPE_CHECKING:
    from .torch_networks import TorchNetworks

logger = logging.getLogger(__name__)

# The networks, loaded once per worker process.
_networks: TorchNetworks | None = None


def generate_sparring_games(
    checkpoint: Path, critic: Path, config: SparringConfig
) -> Transitions:
    """``config.games`` games of the model, alternating colours."""
    processes = config.processes or os.cpu_count() or 1
    play = partial(play_sparring_game, config=config)
    log_every = max(1, config.games // 10)
    games: list[list[Step]] = []
    with multiprocessing.Pool(
        processes, initializer=_load_networks, initargs=(checkpoint, critic)
    ) as pool:
        for game in pool.imap(play, range(config.games), chunksize=4):
            games.append(game)
            if len(games) % log_every == 0:
                logger.info("played %d / %d games", len(games), config.games)
    return transitions_from_games(games)


def play_sparring_game(index: int, config: SparringConfig) -> list[Step]:
    """Game ``index``: the model is White in even, Black in odd games."""
    sequence = np.random.SeedSequence([config.seed, index])
    seeds = [int(seed) for seed in sequence.generate_state(4)]
    moves = config.opening_moves
    model = RandomOpening(_model(config, seeds[0]), moves, seeds[1])
    other = RandomOpening(_opponent(config, seeds[2]), moves, seeds[3])
    if index % 2 == 0:
        return play_steps(model, other)
    return play_steps(other, model)


def _load_networks(checkpoint: Path, critic: Path) -> None:
    from .critic import load_critic
    from .model import load_checkpoint
    from .torch_networks import TorchNetworks

    global _networks
    torch.set_num_threads(1)  # one game per process, many processes
    _networks = TorchNetworks(
        load_checkpoint(checkpoint, "cpu"), load_critic(critic)
    )


def _model(config: SparringConfig, seed: int) -> Opponent:
    from .model_player import ModelOpponent

    if _networks is None:
        raise RuntimeError("networks not loaded")
    return ModelOpponent(_networks, config.lookahead, seed=seed)


def _opponent(config: SparringConfig, seed: int) -> Opponent:
    if config.opponent == "model":
        return _model(config, seed)
    from .engine import AlphaBetaOpponent

    return AlphaBetaOpponent(config.depth, seed=seed)
