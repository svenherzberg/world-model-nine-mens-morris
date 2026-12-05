"""Smoke tests for the PyTorch part. Skipped if PyTorch is missing."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import ModelConfig, TrainConfig  # noqa: E402
from morris_world_model.data import (  # noqa: E402
    generate_transitions,
    save_transitions,
)
from morris_world_model.evaluation import (  # noqa: E402
    successor_accuracy,
    validation_metrics,
)
from morris_world_model.model import (  # noqa: E402
    JEPAWorldModel,
    load_checkpoint,
)
from morris_world_model.tensors import TransitionTensors  # noqa: E402
from morris_world_model.train import train  # noqa: E402

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)


def test_forward_shapes() -> None:
    data = generate_transitions(num_games=2, max_plies=30)
    tensors = TransitionTensors.from_transitions(data, torch.device("cpu"))
    model = JEPAWorldModel(SMALL)
    latents, predicted, targets = model(
        tensors.states, tensors.actions, tensors.next_states
    )
    assert latents.shape == (len(data), SMALL.latent_dim)
    assert predicted.shape == targets.shape == latents.shape
    assert not targets.requires_grad


def test_target_encoder_follows_encoder() -> None:
    model = JEPAWorldModel(SMALL)
    with torch.no_grad():
        for parameter in model.encoder.parameters():
            parameter.add_(1.0)
    before = [p.clone() for p in model.target_encoder.parameters()]
    model.update_target_encoder()
    after = list(model.target_encoder.parameters())
    for old, new in zip(before, after, strict=True):
        assert not torch.equal(old, new)


def test_metrics_are_in_range() -> None:
    data = generate_transitions(num_games=2, max_plies=30)
    tensors = TransitionTensors.from_transitions(data, torch.device("cpu"))
    model = JEPAWorldModel(SMALL)
    metrics = validation_metrics(model, tensors, batch_size=16)
    accuracy = successor_accuracy(model, data.states[:5], torch.device("cpu"))
    assert metrics["val_loss"] >= 0
    assert metrics["latent_std"] >= 0
    assert 0.0 <= accuracy <= 1.0


def test_training_end_to_end(tmp_path: Path) -> None:
    data_path = tmp_path / "data.npz"
    checkpoint_path = tmp_path / "model.pt"
    save_transitions(
        generate_transitions(num_games=10, max_plies=40), data_path
    )
    config = TrainConfig(epochs=1, batch_size=64, eval_states=5, device="cpu")

    model = train(data_path, checkpoint_path, SMALL, config)
    loaded = load_checkpoint(checkpoint_path).state_dict()

    for name, value in model.state_dict().items():
        assert torch.equal(value, loaded[name])
