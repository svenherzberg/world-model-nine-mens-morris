"""What does the latent space know? Positions, labels, PCA and probes.

Everything here is plain NumPy, so it works on any vectors: latents of
the model or, as a baseline, the raw state features.

* PCA projects the latents to 2D for plotting.
* Linear probes ask whether a property can be read off the latents
  with a linear function, measured on games the probe has not seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .data import play_random_game
from .encoding import encode_state
from .game import FLYING_PIECES, GameState, Player, piece_count, winner


class Phase(IntEnum):
    """Game phase of the player to move."""

    PLACING = 0
    MOVING = 1
    FLYING = 2


class Outcome(IntEnum):
    """How the game a position comes from ended."""

    WHITE_WINS = 0
    BLACK_WINS = 1
    UNDECIDED = 2  # cut off at the maximum number of plies


@dataclass(frozen=True)
class Positions:
    """Positions from self-play games with properties to probe for."""

    features: np.ndarray  # (n, STATE_DIM) encoded states
    phases: np.ndarray  # (n,) Phase values
    material: np.ndarray  # (n,) white minus black pieces
    outcomes: np.ndarray  # (n,) Outcome values
    game_ids: np.ndarray  # (n,)

    def __len__(self) -> int:
        return len(self.phases)

    def subset(self, mask: np.ndarray) -> Positions:
        return Positions(
            features=self.features[mask],
            phases=self.phases[mask],
            material=self.material[mask],
            outcomes=self.outcomes[mask],
            game_ids=self.game_ids[mask],
        )


def game_phase(state: GameState) -> Phase:
    player = state.to_move
    if state.hand(player) > 0:
        return Phase.PLACING
    if len(state.points_of(player)) == FLYING_PIECES:
        return Phase.FLYING
    return Phase.MOVING


def material(state: GameState) -> int:
    return piece_count(state, Player.WHITE) - piece_count(state, Player.BLACK)


def collect_positions(
    num_games: int,
    max_plies: int,
    max_positions: int,
    seed: int,
    include_final: bool = False,
) -> Positions:
    """Positions from random games, at most ``max_positions`` of them.

    With ``include_final``, the last position of every game is added,
    which for decided games is the won (or lost) position itself.
    """
    rng = np.random.default_rng(seed)
    rows: list[tuple[np.ndarray, int, int, int, int]] = []
    for game_id in range(num_games):
        steps = play_random_game(rng, max_plies)
        if not steps:
            continue
        outcome = _outcome(steps[-1][2])
        states = [state for state, _, _ in steps]
        if include_final:
            states.append(steps[-1][2])
        for state in states:
            rows.append(
                (
                    encode_state(state),
                    game_phase(state),
                    material(state),
                    outcome,
                    game_id,
                )
            )

    if len(rows) > max_positions:
        chosen = rng.choice(len(rows), size=max_positions, replace=False)
        rows = [rows[i] for i in np.sort(chosen)]
    features, phases, materials, outcomes, game_ids = zip(*rows, strict=True)
    return Positions(
        features=np.stack(features),
        phases=np.asarray(phases),
        material=np.asarray(materials),
        outcomes=np.asarray(outcomes),
        game_ids=np.asarray(game_ids),
    )


def pca_2d(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D projection and the variance share of the two components."""
    centered = vectors - vectors.mean(axis=0)
    _, singular_values, components = np.linalg.svd(
        centered, full_matrices=False
    )
    variance = singular_values**2
    share = variance[:2] / variance.sum()
    return centered @ components[:2].T, share


@dataclass(frozen=True)
class ProbeResults:
    phase_accuracy: float
    phase_chance: float  # share of the most common phase
    material_r2: float
    outcome_accuracy: float  # decided games only
    outcome_chance: float


def probe(
    vectors: np.ndarray,
    positions: Positions,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> ProbeResults:
    """Linear probes, trained and tested on different games."""
    is_test = held_out_games(positions.game_ids, test_fraction, seed)
    train, test = ~is_test, is_test

    phase_accuracy = _classify(
        vectors[train],
        positions.phases[train],
        vectors[test],
        positions.phases[test],
    )
    material_r2 = _regress(
        vectors[train],
        positions.material[train],
        vectors[test],
        positions.material[test],
    )

    decided = positions.outcomes != Outcome.UNDECIDED
    outcome_accuracy = _classify(
        vectors[train & decided],
        positions.outcomes[train & decided],
        vectors[test & decided],
        positions.outcomes[test & decided],
    )
    return ProbeResults(
        phase_accuracy=phase_accuracy,
        phase_chance=_majority_share(positions.phases[test]),
        material_r2=material_r2,
        outcome_accuracy=outcome_accuracy,
        outcome_chance=_majority_share(positions.outcomes[test & decided]),
    )


@dataclass(frozen=True)
class OutcomeDirection:
    """Held-out positions along the learned "White wins" direction."""

    scores: np.ndarray  # (m,) projection of decided test positions
    outcomes: np.ndarray  # (m,) how those games really ended


def outcome_direction(
    vectors: np.ndarray,
    positions: Positions,
    test_fraction: float = 0.2,
    seed: int = 0,
) -> OutcomeDirection:
    """Project unseen games onto the direction that separates winners.

    A linear regression on the training games maps every vector to +1
    (White wins) or -1 (Black wins). Its weights define one direction in
    latent space. The returned scores are for games it has not seen, so
    a separation between the two groups is not fitted, but found.
    Empty if the training games do not contain wins of both players.
    """
    is_test = held_out_games(positions.game_ids, test_fraction, seed)
    decided = positions.outcomes != Outcome.UNDECIDED
    train, test = ~is_test & decided, is_test & decided
    if len(np.unique(positions.outcomes[train])) < 2:
        empty = np.empty(0)
        return OutcomeDirection(scores=empty, outcomes=empty.astype(int))
    target = np.where(positions.outcomes[train] == Outcome.WHITE_WINS, 1, -1)
    weights = _ridge_fit(vectors[train], target.astype(float))
    scores = _with_bias(vectors[test]) @ weights
    return OutcomeDirection(scores=scores, outcomes=positions.outcomes[test])


def _outcome(final_state: GameState) -> Outcome:
    result = winner(final_state)
    if result is Player.WHITE:
        return Outcome.WHITE_WINS
    if result is Player.BLACK:
        return Outcome.BLACK_WINS
    return Outcome.UNDECIDED


def held_out_games(
    game_ids: np.ndarray, test_fraction: float, seed: int
) -> np.ndarray:
    """Mask of rows from a random ``test_fraction`` of the games."""
    games = np.unique(game_ids)
    rng = np.random.default_rng(seed)
    count = max(1, int(len(games) * test_fraction))
    return np.isin(game_ids, rng.choice(games, size=count, replace=False))


def _ridge_fit(
    inputs: np.ndarray, targets: np.ndarray, strength: float = 1e-2
) -> np.ndarray:
    """Least squares with a small L2 penalty and a bias column."""
    x = _with_bias(inputs)
    penalty = strength * np.eye(x.shape[1])
    penalty[-1, -1] = 0.0  # do not penalise the bias
    return np.linalg.solve(x.T @ x + penalty, x.T @ targets)


def _with_bias(inputs: np.ndarray) -> np.ndarray:
    return np.hstack([inputs, np.ones((len(inputs), 1))])


def _classify(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
) -> float:
    """Accuracy of a linear one-vs-rest classifier.

    NaN if training or test set holds fewer than two classes: then
    there is nothing to tell apart (happens with very few games).
    """
    classes = np.unique(train_y)
    if len(classes) < 2 or len(np.unique(test_y)) < 2:
        return float("nan")
    one_hot = (train_y[:, None] == classes[None, :]).astype(float)
    weights = _ridge_fit(train_x, one_hot)
    scores = _with_bias(test_x) @ weights
    predicted = classes[scores.argmax(axis=1)]
    return float((predicted == test_y).mean())


def _regress(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
) -> float:
    """R^2 of a linear regression on the test set."""
    weights = _ridge_fit(train_x, train_y.astype(float))
    predicted = _with_bias(test_x) @ weights
    residual = ((test_y - predicted) ** 2).sum()
    total = ((test_y - test_y.mean()) ** 2).sum()
    return float(1.0 - residual / total)


def _majority_share(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return float("nan")
    _, counts = np.unique(labels, return_counts=True)
    return float(counts.max() / counts.sum())
