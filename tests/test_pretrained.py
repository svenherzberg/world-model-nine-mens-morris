"""The shipped networks load and play. Skipped without PyTorch."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import PRETRAINED_DIR  # noqa: E402
from morris_world_model.critic import load_critic  # noqa: E402
from morris_world_model.game import (  # noqa: E402
    Action,
    ActionKind,
    Player,
    legal_actions,
)
from morris_world_model.model import load_checkpoint  # noqa: E402
from morris_world_model.model_player import ModelOpponent  # noqa: E402
from morris_world_model.session import GameSession  # noqa: E402
from morris_world_model.torch_networks import TorchNetworks  # noqa: E402


def _model_player() -> ModelOpponent:
    world_model = load_checkpoint(PRETRAINED_DIR / "world_model.pt")
    critic = load_critic(PRETRAINED_DIR / "critic.pt")
    return ModelOpponent(TorchNetworks(world_model, critic), seed=0)


def test_shipped_model_answers_in_a_browser_game() -> None:
    session = GameSession.start(_model_player(), Player.WHITE)
    session.play(Action(ActionKind.PLACE, 4))
    snapshot = session.snapshot()
    assert snapshot["toMove"] == "white"
    assert len(snapshot["lastActions"]) == 1
    assert snapshot["legal"]


def test_shipped_model_opens_as_white() -> None:
    session = GameSession.start(_model_player(), Player.BLACK)
    assert session.state.to_move is Player.BLACK
    assert legal_actions(session.state)
