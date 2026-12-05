"""Sparring games of the model. Skipped without PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import (  # noqa: E402
    CriticConfig,
    ModelConfig,
    SparringConfig,
)
from morris_world_model.critic import Critic, save_critic  # noqa: E402
from morris_world_model.data import Outcome  # noqa: E402
from morris_world_model.model import (  # noqa: E402
    JEPAWorldModel,
    save_checkpoint,
)
from morris_world_model.sparring import generate_sparring_games  # noqa: E402

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)


def _networks(tmp_path: Path) -> tuple[Path, Path]:
    torch.manual_seed(0)
    checkpoint = tmp_path / "world_model.pt"
    critic = tmp_path / "critic.pt"
    save_checkpoint(JEPAWorldModel(SMALL), checkpoint)
    save_critic(Critic(8, 8), CriticConfig(hidden_dim=8), critic)
    return checkpoint, critic


@pytest.mark.parametrize("opponent", ["alphabeta", "model"])
def test_sparring_games_are_recorded(tmp_path: Path, opponent: str) -> None:
    checkpoint, critic = _networks(tmp_path)
    config = SparringConfig(
        games=2, opponent=opponent, depth=1, lookahead=1, processes=1
    )
    games = generate_sparring_games(checkpoint, critic, config)
    assert len(np.unique(games.game_ids)) == 2
    assert set(np.unique(games.outcomes)) <= set(Outcome)
