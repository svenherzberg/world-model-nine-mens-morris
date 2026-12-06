"""Command line interface.

Usage::

    python -m morris_world_model generate   # record random games
    python -m morris_world_model teacher    # record engine games
    python -m morris_world_model train      # train the world model
    python -m morris_world_model train-critic  # learn who wins
    python -m morris_world_model plan       # solve planning puzzles
    python -m morris_world_model latent     # inspect the latent space
    python -m morris_world_model llm        # same puzzles for an LLM
    python -m morris_world_model match      # model against random moves
    python -m morris_world_model play       # play in the browser
"""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import numpy as np

from .config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CRITIC_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_FIGURE_PATH,
    DEFAULT_MACRO_PATH,
    DEFAULT_TEACHER_PATH,
    PRETRAINED_DIR,
    CriticConfig,
    DataConfig,
    LatentConfig,
    LlmConfig,
    MacroConfig,
    MatchConfig,
    ModelConfig,
    PlanConfig,
    PlayConfig,
    SparringConfig,
    TeacherConfig,
    TrainConfig,
)
from .data import Outcome, generate_transitions, save_transitions
from .opponents import Opponent, RandomOpponent

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="morris_world_model",
        description="A JEPA world model for Nine Men's Morris.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _add_generate_command(commands)
    _add_teacher_command(commands)
    _add_sparring_command(commands)
    _add_train_command(commands)
    _add_train_critic_command(commands)
    _add_train_macro_command(commands)
    _add_plan_command(commands)
    _add_latent_command(commands)
    _add_llm_command(commands)
    _add_match_command(commands)
    _add_play_command(commands)
    _add_build_site_command(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    handlers = {
        "generate": _generate,
        "teacher": _teacher,
        "sparring": _sparring,
        "train": _train,
        "train-critic": _train_critic,
        "train-macro": _train_macro,
        "plan": _plan,
        "latent": _latent,
        "llm": _llm,
        "match": _match,
        "play": _play,
        "build-site": _build_site,
    }
    handlers[args.command](args)


def _add_generate_command(commands: argparse._SubParsersAction) -> None:
    generate = commands.add_parser(
        "generate", help="record random self-play games"
    )
    generate.add_argument("--games", type=int, default=DataConfig.num_games)
    generate.add_argument(
        "--max-plies", type=int, default=DataConfig.max_plies
    )
    generate.add_argument("--seed", type=int, default=DataConfig.seed)
    generate.add_argument("--out", type=Path, default=DEFAULT_DATA_PATH)


def _add_teacher_command(commands: argparse._SubParsersAction) -> None:
    teacher = commands.add_parser(
        "teacher", help="record games of the alpha-beta engine against itself"
    )
    teacher.add_argument("--games", type=int, default=TeacherConfig.num_games)
    teacher.add_argument("--depth", type=int, default=TeacherConfig.depth)
    teacher.add_argument(
        "--opening-moves",
        type=int,
        default=TeacherConfig.opening_moves,
        help="random actions per side at the start, for variety",
    )
    teacher.add_argument(
        "--epsilon",
        type=float,
        default=TeacherConfig.epsilon,
        help="share of random moves after the opening",
    )
    teacher.add_argument(
        "--processes",
        type=int,
        default=TeacherConfig.processes,
        help="parallel processes, 0 = one per CPU core",
    )
    teacher.add_argument("--seed", type=int, default=TeacherConfig.seed)
    teacher.add_argument("--out", type=Path, default=DEFAULT_TEACHER_PATH)


def _add_sparring_command(commands: argparse._SubParsersAction) -> None:
    sparring = commands.add_parser(
        "sparring",
        help="record games of the model, to train its critic on",
    )
    _add_player_arguments(sparring)
    sparring.add_argument(
        "--opponent",
        choices=["alphabeta", "model"],
        default=SparringConfig.opponent,
    )
    sparring.add_argument(
        "--depth",
        type=int,
        default=SparringConfig.depth,
        help="search depth of the alpha-beta opponent",
    )
    sparring.add_argument("--games", type=int, default=SparringConfig.games)
    sparring.add_argument(
        "--opening-moves",
        type=int,
        default=SparringConfig.opening_moves,
        help="random actions per side at the start, for variety",
    )
    sparring.add_argument(
        "--processes",
        type=int,
        default=SparringConfig.processes,
        help="parallel processes, 0 = one per CPU core",
    )
    sparring.add_argument("--seed", type=int, default=SparringConfig.seed)
    sparring.add_argument("--out", type=Path, required=True)


def _add_train_command(commands: argparse._SubParsersAction) -> None:
    train = commands.add_parser("train", help="train the world model")
    _add_data_argument(train)
    train.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    train.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    train.add_argument(
        "--rollout-steps",
        type=int,
        default=TrainConfig.rollout_steps,
        help="moves imagined ahead per training example, 1 = single step",
    )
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


def _add_train_critic_command(commands: argparse._SubParsersAction) -> None:
    critic = commands.add_parser(
        "train-critic",
        help="learn from game outcomes how likely White is to win",
    )
    critic.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    critic.add_argument("--critic", type=Path, default=DEFAULT_CRITIC_PATH)
    _add_data_argument(critic)
    critic.add_argument("--epochs", type=int, default=CriticConfig.epochs)
    critic.add_argument(
        "--hidden-dim", type=int, default=CriticConfig.hidden_dim
    )
    critic.add_argument(
        "--draws",
        action="store_true",
        help="games without a winner count as 1/2 instead of not at all",
    )
    critic.add_argument(
        "--imagined-steps",
        type=int,
        default=CriticConfig.imagined_steps,
        help="also train on positions imagined up to this many actions "
        "ahead, as the search sees them (0: off)",
    )
    critic.add_argument("--device", default=CriticConfig.device)
    critic.add_argument("--seed", type=int, default=CriticConfig.seed)


def _add_train_macro_command(commands: argparse._SubParsersAction) -> None:
    macro = commands.add_parser(
        "train-macro",
        help="train the coarse level for hierarchical planning: jumps "
        "of four moves on the frozen world model (H-JEPA experiment)",
    )
    macro.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    macro.add_argument("--macro", type=Path, default=DEFAULT_MACRO_PATH)
    _add_data_argument(macro)
    macro.add_argument("--epochs", type=int, default=MacroConfig.epochs)
    macro.add_argument(
        "--jumps",
        type=int,
        default=MacroConfig.jumps,
        help="jumps imagined ahead per training example",
    )
    macro.add_argument("--macro-dim", type=int, default=MacroConfig.macro_dim)
    macro.add_argument("--device", default=MacroConfig.device)
    macro.add_argument("--seed", type=int, default=MacroConfig.seed)


def _add_plan_command(commands: argparse._SubParsersAction) -> None:
    plan = commands.add_parser(
        "plan", help="solve random puzzles with the trained model"
    )
    plan.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    plan.add_argument(
        "--horizon",
        type=int,
        default=PlanConfig.horizon,
        help="actions between start and goal",
    )
    plan.add_argument("--beam-width", type=int, default=PlanConfig.beam_width)
    plan.add_argument(
        "--merge-radius",
        type=float,
        default=PlanConfig.merge_radius,
        help="keep one of several candidates imagined this close "
        "together (0: off)",
    )
    plan.add_argument(
        "--macro",
        type=Path,
        default=None,
        help="macro model (train-macro) for hierarchical planning",
    )
    plan.add_argument(
        "--hierarchy",
        choices=["subgoals", "reanchor", "both"],
        default=PlanConfig.hierarchy,
        help="with --macro: rank by subgoals, re-imagine segment ends "
        "with jumps, or both",
    )
    plan.add_argument("--puzzles", type=int, default=PlanConfig.num_puzzles)
    plan.add_argument(
        "--show",
        type=int,
        default=PlanConfig.show,
        help="number of puzzles printed in full",
    )
    plan.add_argument(
        "--show-failures",
        action="store_true",
        help="also print every failed puzzle in full",
    )
    plan.add_argument(
        "--trace",
        type=int,
        default=PlanConfig.trace,
        help="best candidates per search depth shown for printed puzzles",
    )
    plan.add_argument("--device", default=PlanConfig.device)
    plan.add_argument("--seed", type=int, default=PlanConfig.seed)


def _add_latent_command(commands: argparse._SubParsersAction) -> None:
    latent = commands.add_parser(
        "latent", help="probe and plot the latent space of a trained model"
    )
    latent.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    latent.add_argument("--games", type=int, default=LatentConfig.num_games)
    latent.add_argument(
        "--figure",
        type=Path,
        default=DEFAULT_FIGURE_PATH,
        help="where to save the plot (needs matplotlib)",
    )
    latent.add_argument(
        "--no-figure", action="store_true", help="only print the probes"
    )
    latent.add_argument(
        "--untrained",
        action="store_true",
        help="control: a randomly initialised model instead",
    )
    latent.add_argument(
        "--tsne",
        type=Path,
        default=None,
        help="also save t-SNE maps of the trained and an untrained model "
        "here (needs scikit-learn)",
    )
    latent.add_argument("--device", default=LatentConfig.device)
    latent.add_argument("--seed", type=int, default=LatentConfig.seed)


def _add_llm_command(commands: argparse._SubParsersAction) -> None:
    llm = commands.add_parser(
        "llm", help="let an LLM solve the same puzzles (needs an API key)"
    )
    llm.add_argument("--model", default=LlmConfig.model)
    llm.add_argument(
        "--horizons", type=int, nargs="+", default=list(LlmConfig.horizons)
    )
    llm.add_argument("--puzzles", type=int, default=LlmConfig.num_puzzles)
    llm.add_argument("--max-tokens", type=int, default=LlmConfig.max_tokens)
    llm.add_argument(
        "--show",
        type=int,
        default=LlmConfig.show,
        help="answers printed in full per horizon",
    )
    llm.add_argument("--answers", type=Path, default=LlmConfig.answers)
    llm.add_argument("--seed", type=int, default=LlmConfig.seed)


def _add_match_command(commands: argparse._SubParsersAction) -> None:
    match = commands.add_parser(
        "match", help="let the model play a series of games"
    )
    _add_player_arguments(match)
    match.add_argument(
        "--opponent",
        choices=["random", "alphabeta"],
        default=MatchConfig.opponent,
    )
    match.add_argument(
        "--depth",
        type=int,
        default=MatchConfig.depth,
        help="search depth of the alpha-beta opponent",
    )
    match.add_argument("--games", type=int, default=MatchConfig.games)
    match.add_argument(
        "--processes",
        type=int,
        default=0,
        help="games played in parallel, 0 = one per CPU core",
    )
    match.add_argument(
        "--opening-moves",
        type=int,
        default=0,
        help="random actions per side at the start, so games differ",
    )
    match.add_argument(
        "--oracle-latents",
        action="store_true",
        help="diagnostic: judge the real positions instead of imagined "
        "ones (not a legitimate player)",
    )
    match.add_argument("--device", default=MatchConfig.device)
    match.add_argument("--seed", type=int, default=MatchConfig.seed)


def _add_play_command(commands: argparse._SubParsersAction) -> None:
    play = commands.add_parser("play", help="play in the browser")
    play.add_argument("--port", type=int, default=PlayConfig.port)
    play.add_argument(
        "--opponent",
        choices=["model", "random"],
        default=PlayConfig.opponent,
    )
    _add_player_arguments(play)
    play.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open a browser window",
    )


def _add_build_site_command(commands: argparse._SubParsersAction) -> None:
    site = commands.add_parser(
        "build-site",
        help="build the browser demo: a static site, no server needed",
    )
    site.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    site.add_argument("--critic", type=Path, default=DEFAULT_CRITIC_PATH)
    site.add_argument("--out", type=Path, default=Path("site"))


def _add_data_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[DEFAULT_DATA_PATH],
        help="one or more game files, e.g. random and teacher games",
    )


def _add_player_arguments(parser: argparse.ArgumentParser) -> None:
    """What the model needs to play: both networks and a lookahead."""
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH
    )
    parser.add_argument("--critic", type=Path, default=DEFAULT_CRITIC_PATH)
    parser.add_argument(
        "--lookahead",
        type=int,
        default=PlayConfig.lookahead_turns,
        help="turns imagined ahead: own turn plus replies",
    )
    parser.add_argument(
        "--quiescence",
        type=int,
        default=PlayConfig.quiescence_turns,
        help="turns of mills imagined beyond the lookahead, 0 = none",
    )


def _generate(args: argparse.Namespace) -> None:
    transitions = generate_transitions(args.games, args.max_plies, args.seed)
    save_transitions(transitions, args.out)
    logger.info("saved %d transitions to %s", len(transitions), args.out)


def _teacher(args: argparse.Namespace) -> None:
    from .teacher import generate_teacher_games

    config = TeacherConfig(
        num_games=args.games,
        depth=args.depth,
        opening_moves=args.opening_moves,
        epsilon=args.epsilon,
        seed=args.seed,
        processes=args.processes,
    )
    transitions = generate_teacher_games(config)
    save_transitions(transitions, args.out)
    decided = np.unique(
        transitions.game_ids[transitions.outcomes != Outcome.UNDECIDED]
    )
    logger.info(
        "saved %d transitions from %d games (%d decided) to %s",
        len(transitions),
        config.num_games,
        len(decided),
        args.out,
    )


def _sparring(args: argparse.Namespace) -> None:
    checkpoint = _own_or_pretrained(args.checkpoint, DEFAULT_CHECKPOINT_PATH)
    critic = _own_or_pretrained(args.critic, DEFAULT_CRITIC_PATH)
    _require_file(checkpoint, "trained model", "train")
    _require_file(critic, "trained critic", "train-critic")

    from .sparring import generate_sparring_games

    config = SparringConfig(
        games=args.games,
        opponent=args.opponent,
        depth=args.depth,
        lookahead=args.lookahead,
        opening_moves=args.opening_moves,
        seed=args.seed,
        processes=args.processes,
    )
    transitions = generate_sparring_games(checkpoint, critic, config)
    save_transitions(transitions, args.out)
    outcomes = transitions.outcomes[
        np.append(transitions.game_ids[1:] != transitions.game_ids[:-1], True)
    ]
    logger.info(
        "saved %d games to %s: White won %d, Black %d, no winner %d",
        config.games,
        args.out,
        (outcomes == Outcome.WHITE_WINS).sum(),
        (outcomes == Outcome.BLACK_WINS).sum(),
        (outcomes == Outcome.UNDECIDED).sum(),
    )


def _train(args: argparse.Namespace) -> None:
    for path in args.data:
        _require_file(path, "training data", "generate")

    # Imported here so that generating data works without PyTorch.
    from .train import train

    train_config = TrainConfig(
        epochs=args.epochs,
        rollout_steps=args.rollout_steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        variance_weight=args.variance_weight,
        device=args.device,
        seed=args.seed,
    )
    train(args.data, args.checkpoint, ModelConfig(), train_config)


def _train_critic(args: argparse.Namespace) -> None:
    _require_file(args.checkpoint, "trained model", "train")

    for path in args.data:
        _require_file(path, "game data", "generate")

    from .critic import save_critic, train_critic
    from .data import load_many
    from .device import resolve_device
    from .model import load_checkpoint

    device = resolve_device(args.device)
    critic_config = CriticConfig(
        hidden_dim=args.hidden_dim,
        draws=args.draws,
        imagined_steps=args.imagined_steps,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    world_model = load_checkpoint(args.checkpoint, device)
    games = load_many(args.data)
    critic = train_critic(world_model, games, critic_config, device)
    save_critic(critic, critic_config, args.critic)
    logger.info("saved critic to %s", args.critic)


def _train_macro(args: argparse.Namespace) -> None:
    args.checkpoint = _own_or_pretrained(
        args.checkpoint, DEFAULT_CHECKPOINT_PATH
    )
    _require_file(args.checkpoint, "trained model", "train")
    for path in args.data:
        _require_file(path, "game data", "generate")

    from .data import load_many
    from .device import resolve_device
    from .hierarchy import save_macro, train_macro
    from .model import load_checkpoint

    device = resolve_device(args.device)
    config = MacroConfig(
        jumps=args.jumps,
        macro_dim=args.macro_dim,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
    )
    world_model = load_checkpoint(args.checkpoint, device)
    macro = train_macro(world_model, load_many(args.data), config, device)
    save_macro(macro, args.macro)
    logger.info("saved macro model to %s", args.macro)


def _plan(args: argparse.Namespace) -> None:
    args.checkpoint = _own_or_pretrained(
        args.checkpoint, DEFAULT_CHECKPOINT_PATH
    )
    _require_file(args.checkpoint, "trained model", "train")

    from .demo import run_planning_demo

    plan_config = PlanConfig(
        horizon=args.horizon,
        beam_width=args.beam_width,
        merge_radius=args.merge_radius,
        macro=args.macro,
        hierarchy=args.hierarchy,
        num_puzzles=args.puzzles,
        show=args.show,
        show_failures=args.show_failures,
        trace=args.trace,
        device=args.device,
        seed=args.seed,
    )
    run_planning_demo(args.checkpoint, plan_config)


def _latent(args: argparse.Namespace) -> None:
    checkpoint = None
    if not args.untrained:
        checkpoint = _own_or_pretrained(
            args.checkpoint, DEFAULT_CHECKPOINT_PATH
        )
        _require_file(checkpoint, "trained model", "train")

    from .latent import run_latent_analysis

    latent_config = LatentConfig(
        num_games=args.games,
        seed=args.seed,
        figure=None if args.no_figure else args.figure,
        device=args.device,
        untrained=args.untrained,
    )
    run_latent_analysis(checkpoint, latent_config)
    if args.tsne is not None:
        if checkpoint is None:
            raise SystemExit("--tsne compares with the trained model")
        from .latent import run_tsne_comparison

        run_tsne_comparison(checkpoint, latent_config, args.tsne)


def _llm(args: argparse.Namespace) -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY to use the LLM baseline.")

    from .llm_baseline import run_llm_baseline
    from .llm_client import AnthropicClient

    llm_config = LlmConfig(
        model=args.model,
        horizons=tuple(args.horizons),
        num_puzzles=args.puzzles,
        seed=args.seed,
        max_tokens=args.max_tokens,
        show=args.show,
        answers=args.answers,
    )
    client = AnthropicClient(llm_config.model, llm_config.max_tokens)
    run_llm_baseline(llm_config, client)


def _match(args: argparse.Namespace) -> None:
    from .match import PlayerFactory, run_match
    from .players import alphabeta_player, model_player, random_player

    checkpoint = _own_or_pretrained(args.checkpoint, DEFAULT_CHECKPOINT_PATH)
    critic = _own_or_pretrained(args.critic, DEFAULT_CRITIC_PATH)
    _require_file(checkpoint, "trained model", "train")
    _require_file(critic, "trained critic", "train-critic")

    make_model = partial(
        model_player,
        checkpoint,
        critic,
        args.lookahead,
        args.quiescence,
        args.oracle_latents,
        args.seed,
    )
    make_opponent: PlayerFactory = partial(random_player, args.seed)
    if args.opponent == "alphabeta":
        make_opponent = partial(alphabeta_player, args.depth, args.seed)
    run_match(
        make_model,
        make_opponent,
        args.games,
        args.processes,
        args.opening_moves,
    )


def _play(args: argparse.Namespace) -> None:
    from .server import serve

    make_opponent: Callable[[], Opponent] = RandomOpponent
    if args.opponent == "model":
        make_opponent = _model_player_factory(args, "cpu")
    serve(make_opponent, args.port, open_browser=not args.no_browser)


def _build_site(args: argparse.Namespace) -> None:
    checkpoint = _own_or_pretrained(args.checkpoint, DEFAULT_CHECKPOINT_PATH)
    critic = _own_or_pretrained(args.critic, DEFAULT_CRITIC_PATH)
    _require_file(checkpoint, "trained model", "train")
    _require_file(critic, "trained critic", "train-critic")

    from .critic import load_critic
    from .model import load_checkpoint
    from .static_site import build_site
    from .torch_networks import export_numpy

    networks = args.out / "networks.npz"
    export_numpy(load_checkpoint(checkpoint), load_critic(critic), networks)
    for path in build_site(args.out, networks):
        logger.info("wrote %s (%d KB)", path, path.stat().st_size // 1024)
    logger.info(
        "serve it with: python -m http.server --directory %s", args.out
    )


def _model_player_factory(
    args: argparse.Namespace, device: object
) -> Callable[[], Opponent]:
    """Load both networks once; every game in the browser gets a fresh
    player, with ties between equally good moves broken at random."""
    checkpoint = _own_or_pretrained(args.checkpoint, DEFAULT_CHECKPOINT_PATH)
    critic_path = _own_or_pretrained(args.critic, DEFAULT_CRITIC_PATH)
    _require_file(checkpoint, "trained model", "train")
    _require_file(critic_path, "trained critic", "train-critic")

    from .critic import load_critic
    from .model import load_checkpoint
    from .model_player import ModelOpponent
    from .torch_networks import TorchNetworks

    networks = TorchNetworks(
        load_checkpoint(checkpoint, device),
        load_critic(critic_path, device),
        device,
    )
    return lambda: ModelOpponent(
        networks, args.lookahead, quiescence_turns=args.quiescence
    )


def _own_or_pretrained(path: Path, default: Path) -> Path:
    """``path``, or the shipped network if the default does not exist.

    Only the default location falls back: a path given on the command
    line is always used as it is.
    """
    shipped = PRETRAINED_DIR / default.name
    if path == default and not path.exists() and shipped.exists():
        logger.info("no %s yet, using the pretrained %s", path, shipped.name)
        return shipped
    return path


def _require_file(path: Path, what: str, command: str) -> None:
    if not path.exists():
        raise SystemExit(
            f"No {what} at {path}. "
            f"Run 'python -m morris_world_model {command}' first."
        )
