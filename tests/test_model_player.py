"""Tests for the world model as a player. Skipped without PyTorch."""

from __future__ import annotations

import pytest

from conftest import make_state

torch = pytest.importorskip("torch")

from morris_world_model.config import ModelConfig  # noqa: E402
from morris_world_model.critic import Critic  # noqa: E402
from morris_world_model.game import (  # noqa: E402
    Action,
    ActionKind,
    Player,
    initial_state,
    legal_actions,
)
from morris_world_model.model import JEPAWorldModel  # noqa: E402
from morris_world_model.model_player import ModelOpponent  # noqa: E402
from morris_world_model.referee import (  # noqa: E402
    TURNS_WITHOUT_MILL,
    Referee,
)

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)


def _player() -> ModelOpponent:
    torch.manual_seed(0)
    return ModelOpponent(JEPAWorldModel(SMALL), Critic(8, 8), seed=0)


def test_plays_a_legal_move() -> None:
    state = initial_state()
    assert _player().choose(state) in legal_actions(state)


def test_finds_a_win_that_the_referee_confirms() -> None:
    # White closes the mill 0-1-2 with 14 -> 2, then takes one of
    # Black's three stones: Black is left with two and loses. Even an
    # untrained critic must find this, because the referee ends the
    # game inside the lookahead.
    state = make_state(white=[0, 1, 14, 21], black=[10, 12, 19])
    assert _player().choose(state) == Action(ActionKind.MOVE, 2, 14)


class _FixedCritic(Critic):
    """Judges every position alike: White wins with ``chance``."""

    def __init__(self, chance: float):
        super().__init__(SMALL.latent_dim, 8)
        self.chance = chance

    def white_wins(self, latents: torch.Tensor) -> torch.Tensor:
        return torch.full((len(latents),), self.chance)


def _judging_alike(chance: float, seed: int) -> ModelOpponent:
    """Looks one turn ahead; only the referee tells moves apart."""
    torch.manual_seed(0)
    return ModelOpponent(
        JEPAWorldModel(SMALL),
        _FixedCritic(chance),
        lookahead_turns=1,
        seed=seed,
    )


# White's stone shuffles 0 <-> 9, Black's 22 <-> 23. The game starts
# with White's stone on 9 and Black to move.
SHUFFLE_START = make_state(
    white=[9, 1, 4, 13], black=[21, 22, 15, 17], to_move=Player.BLACK
)
FORTH = Action(ActionKind.MOVE, 9, 0)


def _shuffled_twice() -> Referee:
    """White to move; 0 -> 9 brings the start position a third time."""
    referee = Referee(SHUFFLE_START)
    for origin, target in [
        (22, 23),
        (9, 0),
        (23, 22),
        (0, 9),
        (22, 23),
        (9, 0),
        (23, 22),
    ]:
        referee.play(Action(ActionKind.MOVE, target, origin))
    return referee


def test_avoids_a_repetition_when_ahead() -> None:
    for seed in range(5):
        referee = _shuffled_twice()
        seen = referee.seen.copy()
        move = _judging_alike(0.9, seed).choose(referee.state, referee)
        assert move != FORTH
        assert referee.seen == seen  # the search used a copy


def test_seeks_a_repetition_when_behind() -> None:
    for seed in range(5):
        referee = _shuffled_twice()
        move = _judging_alike(0.1, seed).choose(referee.state, referee)
        assert move == FORTH


def test_closes_a_mill_before_fifty_moves_run_out() -> None:
    # 14 -> 2 closes the mill 0-1-2; every other move is the 100th
    # turn without a mill, which the referee calls a draw.
    for seed in range(5):
        referee = Referee(
            make_state(white=[0, 1, 14, 21], black=[10, 12, 19, 22])
        )
        referee.turns_without_mill = TURNS_WITHOUT_MILL - 1
        move = _judging_alike(0.9, seed).choose(referee.state, referee)
        assert move == Action(ActionKind.MOVE, 2, 14)
