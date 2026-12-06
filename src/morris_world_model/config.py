"""Hyperparameters, kept in one place."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .encoding import NUM_ACTIONS, STATE_DIM

DEFAULT_DATA_PATH = Path("data/transitions.npz")
DEFAULT_TEACHER_PATH = Path("data/teacher.npz")
DEFAULT_CHECKPOINT_PATH = Path("checkpoints/world_model.pt")
DEFAULT_CRITIC_PATH = Path("checkpoints/critic.pt")
DEFAULT_MACRO_PATH = Path("checkpoints/macro.pt")
# Trained networks shipped with the package, used when no own
# checkpoint exists, so the model can play without training first.
PRETRAINED_DIR = Path(__file__).parent / "pretrained"
DEFAULT_FIGURE_PATH = Path("figures/latent_space.png")
DEFAULT_ANSWERS_PATH = Path("results/llm_answers.jsonl")


@dataclass(frozen=True)
class DataConfig:
    num_games: int = 1000
    max_plies: int = 200  # longer games are cut off (counted as draws)
    seed: int = 0


@dataclass(frozen=True)
class TeacherConfig:
    """Games of the alpha-beta engine against itself."""

    num_games: int = 5000
    depth: int = 2  # search depth of both engines
    opening_moves: int = 4  # random actions per side at the start
    epsilon: float = 0.0  # share of random moves later on
    max_plies: int = 200
    seed: int = 0
    processes: int = 0  # 0: one per CPU core


@dataclass(frozen=True)
class SparringConfig:
    """Games of the model player, to learn from their results."""

    games: int = 2000
    opponent: str = "alphabeta"  # or "model": the model against itself
    depth: int = 2  # of the alpha-beta opponent
    lookahead: int = 2  # turns the model looks ahead
    opening_moves: int = 4  # random actions per side at the start
    seed: int = 0
    processes: int = 0  # 0: one per CPU core


@dataclass(frozen=True)
class ModelConfig:
    state_dim: int = STATE_DIM
    num_actions: int = NUM_ACTIONS
    latent_dim: int = 64
    hidden_dim: int = 256
    action_dim: int = 32  # size of the learned action embedding
    ema_decay: float = 0.99  # how slowly the target encoder follows


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    # Moves the predictor imagines ahead during training, each from its
    # own previous prediction, as in planning. 1 = single-step JEPA.
    rollout_steps: int = 3
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    # Optional anti-collapse term (VICReg-style). Off by default: the
    # EMA target encoder alone should keep the latents spread out.
    variance_weight: float = 0.0
    val_fraction: float = 0.1
    eval_states: int = 200  # positions used for the successor accuracy
    seed: int = 0
    device: str = "auto"  # "auto", "cpu", "cuda" or "mps"


@dataclass(frozen=True)
class MacroConfig:
    """The coarse level: one jump stands for ``steps`` moves."""

    steps: int = 4  # moves per jump
    macro_dim: int = 16  # size of a learned macro action
    action_dim: int = 32
    hidden_dim: int = 256
    # Jumps imagined ahead per training example, each from the previous
    # prediction, as in planning: 3 jumps cover 12 moves.
    jumps: int = 3
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.1  # the same games as the world model's
    seed: int = 0
    device: str = "auto"


@dataclass(frozen=True)
class CriticConfig:
    hidden_dim: int = 64
    # Games without a winner: one half for each side, or left out.
    draws: bool = False
    # Also train on positions imagined 1 to this many actions ahead of
    # a real one, as the search sees them. 0: real positions only.
    imagined_steps: int = 0
    epochs: int = 30
    batch_size: int = 512
    learning_rate: float = 1e-3
    val_fraction: float = 0.1
    seed: int = 0
    device: str = "auto"


@dataclass(frozen=True)
class PlanConfig:
    horizon: int = 3  # actions between start and goal position
    beam_width: int = 64
    # Keep one of several candidates imagined this close together
    # (0: off). See planning.keep_distinct.
    merge_radius: float = 0.0
    # Macro model for hierarchical planning (None: flat search), and
    # what it does: "subgoals", "reanchor" or "both".
    macro: Path | None = None
    hierarchy: str = "subgoals"
    num_puzzles: int = 20
    max_opening_plies: int = 60  # how deep into a game puzzles start
    show: int = 1  # puzzles printed in full
    show_failures: bool = False  # also print every failed puzzle
    trace: int = 0  # best candidates per search depth in printed puzzles
    seed: int = 0
    device: str = "auto"


@dataclass(frozen=True)
class LatentConfig:
    num_games: int = 200  # new games, not seen in training
    max_plies: int = 200
    max_positions: int = 5000
    seed: int = 1  # training data uses seed 0
    figure: Path | None = DEFAULT_FIGURE_PATH  # None: no figure
    device: str = "auto"
    # Control: probe a randomly initialised model instead of the trained
    # one. What it shows too was not learned.
    untrained: bool = False


@dataclass(frozen=True)
class PlayConfig:
    port: int = 8000
    opponent: str = "model"  # or "random"
    lookahead_turns: int = 2  # own turn plus the opponent's reply
    # Turns of mills imagined beyond the lookahead. 2 had the best
    # average against alpha-beta depth 1-3 (stronger player note).
    quiescence_turns: int = 2
    open_browser: bool = True


@dataclass(frozen=True)
class MatchConfig:
    games: int = 100
    lookahead_turns: int = 2
    opponent: str = "random"  # or "alphabeta"
    depth: int = 2  # search depth of the alpha-beta opponent
    seed: int = 0
    device: str = "auto"


@dataclass(frozen=True)
class LlmConfig:
    model: str = "claude-sonnet-5-5"
    horizons: tuple[int, ...] = (1, 2, 3)
    num_puzzles: int = 100
    # Same seed and opening depth as PlanConfig: the LLM gets exactly the
    # puzzles the world model solves.
    max_opening_plies: int = PlanConfig.max_opening_plies
    seed: int = PlanConfig.seed
    max_tokens: int = 4096
    show: int = 2  # answers printed in full per horizon
    answers: Path = DEFAULT_ANSWERS_PATH
