"""The numpy networks compute what the PyTorch ones do. Needs PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import (  # noqa: E402
    PRETRAINED_DIR,
    ModelConfig,
)
from morris_world_model.critic import Critic, load_critic  # noqa: E402
from morris_world_model.data import play_random_game  # noqa: E402
from morris_world_model.encoding import encode_state  # noqa: E402
from morris_world_model.game import winner  # noqa: E402
from morris_world_model.model import (  # noqa: E402
    JEPAWorldModel,
    load_checkpoint,
)
from morris_world_model.model_player import ModelOpponent  # noqa: E402
from morris_world_model.numpy_networks import NumpyNetworks  # noqa: E402
from morris_world_model.torch_networks import (  # noqa: E402
    TorchNetworks,
    export_numpy,
)


def _both(
    world_model: JEPAWorldModel, critic: Critic, tmp_path: Path
) -> tuple[TorchNetworks, NumpyNetworks]:
    path = tmp_path / "networks.npz"
    export_numpy(world_model, critic, path)
    return TorchNetworks(world_model, critic), NumpyNetworks.load(path)


def _positions(count: int) -> list:
    """Positions from random games that are still going on."""
    rng = np.random.default_rng(0)
    positions = []
    while len(positions) < count:
        steps = play_random_game(rng, max_plies=int(rng.integers(5, 60)))
        if winner(steps[-1][2]) is None:
            positions.append(steps[-1][2])
    return positions


def _assert_same_outputs(torch_nets, numpy_nets, state) -> None:
    features = encode_state(state)
    latent = torch_nets.perceive(features)
    np.testing.assert_allclose(
        numpy_nets.perceive(features), latent.numpy(), atol=1e-5
    )
    ids = list(range(0, 1248, 97))
    imagined = torch_nets.imagine(latent, ids)
    np.testing.assert_allclose(
        numpy_nets.imagine(latent.numpy(), ids), imagined.numpy(), atol=1e-5
    )
    np.testing.assert_allclose(
        numpy_nets.white_score(imagined.numpy()),
        torch_nets.white_score(imagined),
        atol=1e-5,
    )


def test_untrained_networks_agree(tmp_path: Path) -> None:
    torch.manual_seed(0)
    small = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)
    torch_nets, numpy_nets = _both(
        JEPAWorldModel(small), Critic(8, 8), tmp_path
    )
    for state in _positions(5):
        _assert_same_outputs(torch_nets, numpy_nets, state)


def test_shipped_networks_agree_and_choose_the_same(tmp_path: Path) -> None:
    torch_nets, numpy_nets = _both(
        load_checkpoint(PRETRAINED_DIR / "world_model.pt"),
        load_critic(PRETRAINED_DIR / "critic.pt"),
        tmp_path,
    )
    for state in _positions(8):
        _assert_same_outputs(torch_nets, numpy_nets, state)
        moves = [
            ModelOpponent(nets, 2, seed=0, quiescence_turns=2).choose(state)
            for nets in (torch_nets, numpy_nets)
        ]
        assert moves[0] == moves[1]
