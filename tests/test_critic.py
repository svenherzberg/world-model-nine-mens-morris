"""Smoke tests for the critic. Skipped if PyTorch is missing."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import CriticConfig, ModelConfig  # noqa: E402
from morris_world_model.critic import (  # noqa: E402
    load_critic,
    save_critic,
    train_critic,
)
from morris_world_model.data import generate_transitions  # noqa: E402
from morris_world_model.model import JEPAWorldModel  # noqa: E402

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)
QUICK = CriticConfig(hidden_dim=8, epochs=2)


def test_critic_trains_and_round_trips(tmp_path: Path) -> None:
    world_model = JEPAWorldModel(SMALL)
    games = generate_transitions(num_games=40, max_plies=150)
    critic = train_critic(world_model, games, QUICK, torch.device("cpu"))

    latents = torch.randn(5, SMALL.latent_dim)
    probabilities = critic.white_score(latents)
    assert probabilities.shape == (5,)
    assert ((probabilities > 0) & (probabilities < 1)).all()

    path = tmp_path / "critic.pt"
    save_critic(critic, QUICK, path)
    loaded = load_critic(path)
    assert torch.allclose(loaded.white_score(latents), probabilities)


def test_critic_trains_on_imagined_positions() -> None:
    world_model = JEPAWorldModel(SMALL)
    games = generate_transitions(num_games=20, max_plies=150)
    config = CriticConfig(hidden_dim=8, epochs=1, imagined_steps=3)
    critic = train_critic(world_model, games, config, torch.device("cpu"))
    assert critic.white_score(torch.randn(3, SMALL.latent_dim)).shape == (3,)


def test_critic_trains_with_draws_as_half() -> None:
    world_model = JEPAWorldModel(SMALL)
    games = generate_transitions(num_games=20, max_plies=40)
    config = CriticConfig(hidden_dim=8, epochs=1, draws=True)
    critic = train_critic(world_model, games, config, torch.device("cpu"))
    assert critic.white_score(torch.randn(3, SMALL.latent_dim)).shape == (3,)
