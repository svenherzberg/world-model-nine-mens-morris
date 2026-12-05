"""Diagnostics: where does the model player lose its strength?

The player can go wrong in two places. The world model may imagine a
position wrongly, or the critic may judge a correctly imagined position
wrongly. The oracle player below removes the first source of error:
it judges the real positions the search reaches. If it plays much
better than the normal player, imagination is the bottleneck; if not,
the critic is.

The oracle is a measuring device, not a player. It reads positions
from the referee that a real player would have to imagine.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .encoding import encode_state
from .game import Action
from .model_player import ModelOpponent
from .referee import Referee
from .torch_networks import TorchNetworks


class OracleLatentPlayer(ModelOpponent):
    """Searches like the model player, but judges real positions."""

    name = "model (oracle latents)"

    def child_latents(
        self,
        referee: Referee,
        latent: torch.Tensor,
        actions: Sequence[Action],
    ) -> torch.Tensor:
        """Target-encoder latents of the true positions after the
        actions: what the predictor tries to imagine."""
        states = []
        for action in actions:
            states.append(encode_state(referee.play(action)))
            referee.undo()
        assert isinstance(self.networks, TorchNetworks)  # needs the target
        return self.networks.encode_target(np.stack(states))
