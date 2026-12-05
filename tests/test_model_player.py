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
    initial_state,
    legal_actions,
)
from morris_world_model.model import JEPAWorldModel  # noqa: E402
from morris_world_model.model_player import ModelOpponent  # noqa: E402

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
