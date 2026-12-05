"""The networks the model player needs, computed with PyTorch.

The player's search (``model_player.py``) talks to its networks only
through three calls: perceive a position, imagine where actions lead,
judge imagined positions. This module answers them with the trained
PyTorch modules; ``numpy_networks.py`` answers them without PyTorch,
for Python in the browser.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .critic import Critic
from .model import JEPAWorldModel


class TorchNetworks:
    def __init__(
        self,
        world_model: JEPAWorldModel,
        critic: Critic,
        device: torch.device | str = "cpu",
    ):
        self.world_model = world_model.eval()
        self.critic = critic.eval()
        self.device = device

    @torch.no_grad()
    def perceive(self, features: np.ndarray) -> torch.Tensor:
        """The encoder's latent of one encoded position."""
        inputs = torch.from_numpy(features).to(self.device).unsqueeze(0)
        return self.world_model.encoder(inputs)[0]

    @torch.no_grad()
    def imagine(
        self, latent: torch.Tensor, action_ids: Sequence[int]
    ) -> torch.Tensor:
        """One imagined latent per action, all from the same latent."""
        ids = torch.tensor(list(action_ids), device=self.device)
        start = latent.expand(len(ids), -1)
        return self.world_model.predictor(start, ids)

    @torch.no_grad()
    def white_score(self, latents: torch.Tensor) -> list[float]:
        """The critic's expected score for White, one per latent."""
        return self.critic.white_score(latents).tolist()

    @torch.no_grad()
    def encode_target(self, features: np.ndarray) -> torch.Tensor:
        """Target-encoder latents of encoded positions (diagnostics)."""
        inputs = torch.from_numpy(features).to(self.device)
        return self.world_model.encode_target(inputs)


def export_numpy(
    world_model: JEPAWorldModel, critic: Critic, path: Path
) -> None:
    """Save what the player needs as plain arrays, for numpy_networks.

    The encoder, the predictor and the critic; not the target encoder,
    which only serves training.
    """
    arrays = {
        name: tensor.detach().cpu().numpy()
        for name, tensor in world_model.state_dict().items()
        if not name.startswith("target_encoder.")
    }
    for name, tensor in critic.state_dict().items():
        arrays[f"critic.{name}"] = tensor.detach().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
