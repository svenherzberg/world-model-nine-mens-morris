"""Command line interface.

Usage::

    python -m morris_world_model generate   # record self-play games
    python -m morris_world_model train      # train the world model
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATA_PATH,
    DataConfig,
    ModelConfig,
    TrainConfig,
)
from .data import generate_transitions, save_transitions

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="morris_world_model",
        description="A JEPA world model for Nine Men's Morris.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate", help="record random self-play games"
    )
    generate.add_argument("--games", type=int, default=DataConfig.num_games)
    generate.add_argument(
        "--max-plies", type=int, default=DataConfig.max_plies
    )
    generate.add_argument("--seed", type=int, default=DataConfig.seed)
    generate.add_argument("--out", type=Path, default=DEFAULT_DATA_PATH)

    train = commands.add_parser("train", help="train the world model")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    train.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    train.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    train.add_argument(
        "--batch-size", type=int, default=TrainConfig.batch_size
    )
    train.add_argument("--lr", type=float, default=TrainConfig.learning_rate)
    train.add_argument(
        "--variance-weight",
        type=float,
        default=TrainConfig.variance_weight,
        help="anti-collapse term, 0 disables it",
    )
    train.add_argument("--device", default=TrainConfig.device)
    train.add_argument("--seed", type=int, default=TrainConfig.seed)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        _generate(args)
    else:
        _train(args)


def _generate(args: argparse.Namespace) -> None:
    transitions = generate_transitions(args.games, args.max_plies, args.seed)
    save_transitions(transitions, args.out)
    logger.info("saved %d transitions to %s", len(transitions), args.out)


def _train(args: argparse.Namespace) -> None:
    if not args.data.exists():
        raise SystemExit(
            f"No training data at {args.data}. "
            "Run 'python -m morris_world_model generate' first."
        )

    # Imported here so that generating data works without PyTorch.
    from .train import train

    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        variance_weight=args.variance_weight,
        device=args.device,
        seed=args.seed,
    )
    train(args.data, args.checkpoint, ModelConfig(), train_config)
