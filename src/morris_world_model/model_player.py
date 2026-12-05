"""The world model as a player: imagine, judge, choose.

LeCun's recipe, applied to a two-player game:

* the **world model** imagines where every legal move leads,
* the opponent's replies are imagined too, assuming the opponent picks
  the reply that is worst for us (minimax),
* the **critic** judges the imagined positions at the end,
* the move with the best worst case is played.

Nothing is looked up: the latents along the way are the predictor's
imagination. The rules engine only acts as the referee. It lists the
legal moves, says whose turn it is and whether the game is over.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .critic import Critic
from .encoding import action_to_id, encode_state
from .game import (
    Action,
    GameState,
    Player,
    apply_action,
    legal_actions,
    winner,
)
from .model import JEPAWorldModel


class ModelOpponent:
    name = "model"

    def __init__(
        self,
        world_model: JEPAWorldModel,
        critic: Critic,
        lookahead_turns: int = 2,
        device: torch.device | str = "cpu",
        seed: int | None = None,
    ):
        """``lookahead_turns``: own turn plus the opponent's reply = 2.

        A turn can hold two actions: a move that closes a mill and the
        removal that follows.
        """
        self.world_model = world_model.eval()
        self.critic = critic.eval()
        self.lookahead_turns = lookahead_turns
        self.device = device
        self._rng = np.random.default_rng(seed)

    @torch.no_grad()
    def choose(self, state: GameState) -> Action:
        me = state.to_move
        root = self.world_model.encoder(self._features(state))[0]
        actions = legal_actions(state)
        values = self._children_values(
            state, root, actions, self.lookahead_turns, me
        )
        best = max(values)
        candidates = [
            a for a, v in zip(actions, values, strict=True) if v == best
        ]
        return candidates[self._rng.integers(len(candidates))]

    def _value(
        self,
        state: GameState,
        latent: torch.Tensor,
        turns_left: int,
        me: Player,
    ) -> float:
        """How good ``state`` is for ``me``: 1 = certain win, 0 = loss."""
        actions = legal_actions(state)
        values = self._children_values(state, latent, actions, turns_left, me)
        return max(values) if state.to_move is me else min(values)

    def _children_values(
        self,
        state: GameState,
        latent: torch.Tensor,
        actions: Sequence[Action],
        turns_left: int,
        me: Player,
    ) -> list[float]:
        """Values of all actions in ``state``, imagined in one batch."""
        imagined = self._imagine(latent, actions, state.to_move)
        values: dict[int, float] = {}
        leaves: list[int] = []
        for index, action in enumerate(actions):
            child = apply_action(state, action)  # referee: turn, game over
            result = winner(child)
            if result is not None:
                values[index] = 1.0 if result is me else 0.0
                continue
            turns = turns_left - (child.to_move is not state.to_move)
            if turns == 0:
                leaves.append(index)
            else:
                values[index] = self._value(child, imagined[index], turns, me)
        if leaves:
            judged = self._judge(imagined[leaves], me)
            for index, value in zip(leaves, judged, strict=True):
                values[index] = value
        return [values[index] for index in range(len(actions))]

    def _imagine(
        self, latent: torch.Tensor, actions: Sequence[Action], player: Player
    ) -> torch.Tensor:
        action_ids = torch.tensor(
            [action_to_id(a, player) for a in actions], device=self.device
        )
        start = latent.expand(len(actions), -1)
        return self.world_model.predictor(start, action_ids)

    def _judge(self, latents: torch.Tensor, me: Player) -> list[float]:
        white_wins = self.critic.white_wins(latents)
        values = white_wins if me is Player.WHITE else 1.0 - white_wins
        return values.tolist()

    def _features(self, state: GameState) -> torch.Tensor:
        features = torch.from_numpy(encode_state(state))
        return features.to(self.device).unsqueeze(0)
