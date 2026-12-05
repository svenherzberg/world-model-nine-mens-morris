"""Self-play data: (state, action, next state) transitions.

Games are played with uniformly random legal moves. There is no
reward and no notion of good or bad moves: the model only learns how
the board changes in response to an action.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .encoding import action_to_id, encode_state
from .game import (
    Action,
    GameState,
    apply_action,
    initial_state,
    legal_actions,
    winner,
)

logger = logging.getLogger(__name__)

Step = tuple[GameState, Action, GameState]


@dataclass(frozen=True)
class Transitions:
    """Encoded transitions, one row per action."""

    states: np.ndarray  # (n, STATE_DIM) float32
    actions: np.ndarray  # (n,) int64 action ids
    next_states: np.ndarray  # (n, STATE_DIM) float32
    game_ids: np.ndarray  # (n,) int32, game each row comes from

    def __len__(self) -> int:
        return len(self.actions)

    def subset(self, mask: np.ndarray) -> Transitions:
        return Transitions(
            states=self.states[mask],
            actions=self.actions[mask],
            next_states=self.next_states[mask],
            game_ids=self.game_ids[mask],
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


def generate_transitions(
    num_games: int, max_plies: int, seed: int = 0
) -> Transitions:
    rng = np.random.default_rng(seed)
    states, actions, next_states, game_ids = [], [], [], []
    log_every = max(1, num_games // 10)

    for game_id in range(num_games):
        for state, action, next_state in play_random_game(rng, max_plies):
            states.append(encode_state(state))
            actions.append(action_to_id(action, state.to_move))
            next_states.append(encode_state(next_state))
            game_ids.append(game_id)
        if (game_id + 1) % log_every == 0:
            logger.info("played %d / %d games", game_id + 1, num_games)

    return Transitions(
        states=np.stack(states),
        actions=np.asarray(actions, dtype=np.int64),
        next_states=np.stack(next_states),
        game_ids=np.asarray(game_ids, dtype=np.int32),
    )


def rollout_starts(game_ids: np.ndarray, steps: int) -> np.ndarray:
    """Rows where ``steps`` consecutive transitions of one game begin.

    Relies on the rows of each game being stored together and in the
    order they were played, as :func:`generate_transitions` does and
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
    )


def load_transitions(path: Path) -> Transitions:
    with np.load(path) as archive:
        return Transitions(
            states=archive["states"],
            actions=archive["actions"],
            next_states=archive["next_states"],
            game_ids=archive["game_ids"],
        )
