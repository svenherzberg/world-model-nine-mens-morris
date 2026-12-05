"""Players for matches, one fresh player per game.

A match plays its games independently, so they can run in parallel
processes. Each process then needs its own players, made from a
recipe that can be sent to it: these functions, bound to their
settings with ``functools.partial``. The last argument is always the
game's number, from which each player draws its own seed.
"""

from __future__ import annotations

import multiprocessing
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .opponents import Opponent, RandomOpponent

if TYPE_CHECKING:
    from .torch_networks import TorchNetworks


def game_seed(seed: int, game: int) -> int:
    """A seed of its own for every game of a match."""
    return int(np.random.SeedSequence([seed, game]).generate_state(1)[0])


def random_player(seed: int, game: int) -> Opponent:
    return RandomOpponent(seed=game_seed(seed, game))


def alphabeta_player(depth: int, seed: int, game: int) -> Opponent:
    from .engine import AlphaBetaOpponent

    return AlphaBetaOpponent(depth, seed=game_seed(seed, game))


def model_player(
    checkpoint: Path,
    critic: Path,
    lookahead: int,
    quiescence: int,
    oracle: bool,
    seed: int,
    game: int,
) -> Opponent:
    """The model player; ``oracle`` gives the diagnostic variant."""
    from .diagnostics import OracleLatentPlayer
    from .model_player import ModelOpponent

    player = OracleLatentPlayer if oracle else ModelOpponent
    return player(
        _networks(checkpoint, critic),
        lookahead,
        seed=game_seed(seed, game),
        quiescence_turns=quiescence,
    )


@lru_cache(maxsize=4)
def _networks(checkpoint: Path, critic: Path) -> TorchNetworks:
    """Load both networks once per process."""
    import torch

    from .critic import load_critic
    from .model import load_checkpoint
    from .torch_networks import TorchNetworks

    if multiprocessing.parent_process() is not None:
        torch.set_num_threads(1)  # many processes, one game each
    return TorchNetworks(
        load_checkpoint(checkpoint, "cpu"), load_critic(critic, "cpu")
    )
