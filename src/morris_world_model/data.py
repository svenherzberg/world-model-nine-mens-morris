"""Game records: (state, action, next state) transitions and outcomes.

Games come from random legal moves (``generate``) or from the
alpha-beta engine playing itself (``teacher``). Either way, the world
model only learns how the board changes in response to an action; the
outcome of each game is stored with it for the critic.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

from .encoding import action_to_id, encode_state
from .game import (
    Action,
    GameState,
    Player,
    apply_action,
    initial_state,
    legal_actions,
    winner,
)
from .opponents import Opponent
from .referee import Referee

logger = logging.getLogger(__name__)

Step = tuple[GameState, Action, GameState]


class Outcome(IntEnum):
    """How a game ended."""

    WHITE_WINS = 0
    BLACK_WINS = 1
    UNDECIDED = 2  # a draw, or cut off at the maximum number of plies


def game_outcome(final_state: GameState) -> Outcome:
    result = winner(final_state)
    if result is Player.WHITE:
        return Outcome.WHITE_WINS
    if result is Player.BLACK:
        return Outcome.BLACK_WINS
    return Outcome.UNDECIDED


@dataclass(frozen=True)
class Transitions:
    """Encoded transitions, one row per action, games stored in order."""

    states: np.ndarray  # (n, STATE_DIM) float32
    actions: np.ndarray  # (n,) int64 action ids
    next_states: np.ndarray  # (n, STATE_DIM) float32
    game_ids: np.ndarray  # (n,) int32, game each row comes from
    outcomes: np.ndarray  # (n,) int8 Outcome of that game

    def __len__(self) -> int:
        return len(self.actions)

    def subset(self, mask: np.ndarray) -> Transitions:
        return Transitions(
            states=self.states[mask],
            actions=self.actions[mask],
            next_states=self.next_states[mask],
            game_ids=self.game_ids[mask],
            outcomes=self.outcomes[mask],
        )


@dataclass(frozen=True)
class OutcomeExamples:
    """Positions with the result of their game: the critic's data."""

    features: np.ndarray  # (n, STATE_DIM)
    # White's score in that game: 1 win, 0 loss, 0.5 draw.
    white_score: np.ndarray  # (n,) float32
    game_ids: np.ndarray  # (n,)


def white_score(outcomes: np.ndarray) -> np.ndarray:
    """White's score for each outcome: 1 win, 0 loss, 0.5 no winner."""
    score = np.full(len(outcomes), 0.5, dtype=np.float32)
    score[outcomes == Outcome.WHITE_WINS] = 1.0
    score[outcomes == Outcome.BLACK_WINS] = 0.0
    return score


def outcome_examples(
    transitions: Transitions, draws: bool = False
) -> OutcomeExamples:
    """Every position of every game, the final one included.

    Without ``draws`` only decided games count, and the score is the
    winner. With ``draws`` the games without a winner count too, as
    one half for each side.
    """
    games = transitions
    if not draws:
        games = transitions.subset(transitions.outcomes != Outcome.UNDECIDED)
    ids = games.game_ids
    is_last = np.zeros(len(ids), dtype=bool)
    if len(ids):
        is_last = np.append(ids[1:] != ids[:-1], True)
    features = np.concatenate([games.states, games.next_states[is_last]])
    outcomes = np.concatenate([games.outcomes, games.outcomes[is_last]])
    return OutcomeExamples(
        features=features,
        white_score=white_score(outcomes),
        game_ids=np.concatenate([ids, ids[is_last]]),
    )


def play_random_game(rng: np.random.Generator, max_plies: int) -> list[Step]:
    """Play one game with random legal moves.

    The game ends when it is decided or after ``max_plies`` actions.
    """
    state = initial_state()
    steps: list[Step] = []
    for _ in range(max_plies):
        if winner(state) is not None:
            break
        actions = legal_actions(state)
        action = actions[rng.integers(len(actions))]
        next_state = apply_action(state, action)
        steps.append((state, action, next_state))
        state = next_state
    return steps


def play_steps(
    white: Opponent, black: Opponent, max_plies: int | None = None
) -> list[Step]:
    """Play one game between two computer players, recording every step.

    The referee ends the game with a win or a draw by the official
    rules. ``max_plies`` cuts games short; that is only for training
    data, real games are played to the end.
    """
    referee = Referee()
    steps: list[Step] = []
    while not referee.is_over():
        if max_plies is not None and len(steps) >= max_plies:
            break
        state = referee.state
        player = white if state.to_move is Player.WHITE else black
        action = player.choose(state, referee)
        steps.append((state, action, referee.play(action)))
    return steps


def transitions_from_games(games: Sequence[Sequence[Step]]) -> Transitions:
    """Encode recorded games; empty games are skipped."""
    states, actions, next_states, game_ids, outcomes = [], [], [], [], []
    for game_id, steps in enumerate(games):
        if not steps:
            continue
        outcome = game_outcome(steps[-1][2])
        for state, action, next_state in steps:
            states.append(encode_state(state))
            actions.append(action_to_id(action, state.to_move))
            next_states.append(encode_state(next_state))
            game_ids.append(game_id)
            outcomes.append(outcome)
    return Transitions(
        states=np.stack(states),
        actions=np.asarray(actions, dtype=np.int64),
        next_states=np.stack(next_states),
        game_ids=np.asarray(game_ids, dtype=np.int32),
        outcomes=np.asarray(outcomes, dtype=np.int8),
    )


def generate_transitions(
    num_games: int, max_plies: int, seed: int = 0
) -> Transitions:
    """Random self-play games."""
    rng = np.random.default_rng(seed)
    games = []
    log_every = max(1, num_games // 10)
    for game_id in range(num_games):
        games.append(play_random_game(rng, max_plies))
        if (game_id + 1) % log_every == 0:
            logger.info("played %d / %d games", game_id + 1, num_games)
    return transitions_from_games(games)


def concat_transitions(parts: Sequence[Transitions]) -> Transitions:
    """Several datasets as one; game ids are renumbered to stay unique."""
    shifted = []
    offset = 0
    for part in parts:
        shifted.append(part.game_ids.astype(np.int64) + offset)
        offset += int(part.game_ids.max()) + 1 if len(part) else 0
    return Transitions(
        states=np.concatenate([p.states for p in parts]),
        actions=np.concatenate([p.actions for p in parts]),
        next_states=np.concatenate([p.next_states for p in parts]),
        game_ids=np.concatenate(shifted).astype(np.int32),
        outcomes=np.concatenate([p.outcomes for p in parts]),
    )


def rollout_starts(game_ids: np.ndarray, steps: int) -> np.ndarray:
    """Rows where ``steps`` consecutive transitions of one game begin.

    Relies on the rows of each game being stored together and in the
    order they were played, as :func:`transitions_from_games` does and
    :meth:`Transitions.subset` keeps.
    """
    last_start = len(game_ids) - steps
    if last_start < 0:
        return np.empty(0, dtype=np.int64)
    first = np.arange(last_start + 1)
    same_game = game_ids[first] == game_ids[first + steps - 1]
    return first[same_game]


def split_by_game(
    transitions: Transitions, val_fraction: float, seed: int = 0
) -> tuple[Transitions, Transitions]:
    """Split into train and validation set, keeping each game whole.

    Splitting by game instead of by row keeps near-identical positions
    of the same game from ending up in both sets.
    """
    games = np.unique(transitions.game_ids)
    num_val = max(1, int(len(games) * val_fraction))
    rng = np.random.default_rng(seed)
    val_games = rng.choice(games, size=num_val, replace=False)
    is_val = np.isin(transitions.game_ids, val_games)
    return transitions.subset(~is_val), transitions.subset(is_val)


def save_transitions(transitions: Transitions, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        states=transitions.states,
        actions=transitions.actions,
        next_states=transitions.next_states,
        game_ids=transitions.game_ids,
        outcomes=transitions.outcomes,
    )


def load_transitions(path: Path) -> Transitions:
    with np.load(path) as archive:
        if "outcomes" not in archive:
            raise ValueError(
                f"{path} was made by an older version without game "
                "outcomes; generate it again."
            )
        return Transitions(
            states=archive["states"],
            actions=archive["actions"],
            next_states=archive["next_states"],
            game_ids=archive["game_ids"],
            outcomes=archive["outcomes"],
        )


def load_many(paths: Sequence[Path]) -> Transitions:
    """Load and join several files, e.g. random and teacher games."""
    return concat_transitions([load_transitions(path) for path in paths])
