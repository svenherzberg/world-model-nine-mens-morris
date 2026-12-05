"""The numpy networks on their own; no PyTorch needed."""

from __future__ import annotations

import math

import numpy as np

from morris_world_model.encoding import NUM_ACTIONS, STATE_DIM, encode_state
from morris_world_model.game import initial_state, legal_actions
from morris_world_model.model_player import ModelOpponent
from morris_world_model.numpy_networks import NumpyNetworks, erf

LATENT, HIDDEN, ACTION, CRITIC = 8, 16, 4, 8


def _random_networks(seed: int = 0) -> NumpyNetworks:
    """Random weights with the shapes PyTorch would export."""
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}

    def linear(name: str, inputs: int, outputs: int) -> None:
        arrays[f"{name}.weight"] = rng.normal(0, 0.3, (outputs, inputs))
        arrays[f"{name}.bias"] = rng.normal(0, 0.1, outputs)

    def layer_norm(name: str) -> None:
        arrays[f"{name}.weight"] = rng.normal(1, 0.1, HIDDEN)
        arrays[f"{name}.bias"] = rng.normal(0, 0.1, HIDDEN)

    def mlp(prefix: str, inputs: int, outputs: int) -> None:
        linear(f"{prefix}.0", inputs, HIDDEN)
        layer_norm(f"{prefix}.1")
        linear(f"{prefix}.3", HIDDEN, HIDDEN)
        layer_norm(f"{prefix}.4")
        linear(f"{prefix}.6", HIDDEN, outputs)

    mlp("encoder.net", STATE_DIM, LATENT)
    mlp("predictor.net", LATENT + ACTION, LATENT)
    arrays["predictor.action_embedding.weight"] = rng.normal(
        0, 1, (NUM_ACTIONS, ACTION)
    )
    linear("critic.net.0", LATENT, CRITIC)
    linear("critic.net.2", CRITIC, 1)
    return NumpyNetworks(arrays)


def test_erf_is_accurate() -> None:
    xs = np.linspace(-6, 6, 2001)
    exact = np.array([math.erf(x) for x in xs])
    assert np.max(np.abs(erf(xs) - exact)) < 2e-7


def test_shapes_and_ranges() -> None:
    networks = _random_networks()
    latent = networks.perceive(encode_state(initial_state()))
    assert latent.shape == (LATENT,)
    imagined = networks.imagine(latent, [0, 5, 7])
    assert imagined.shape == (3, LATENT)
    scores = networks.white_score(imagined)
    assert len(scores) == 3 and all(0 < s < 1 for s in scores)


def test_the_model_player_runs_on_numpy_alone() -> None:
    player = ModelOpponent(_random_networks(), seed=0, quiescence_turns=2)
    state = initial_state()
    assert player.choose(state) in legal_actions(state)
