"""The world model as a player: imagine, judge, choose.

LeCun's recipe, applied to a two-player game:

* the **world model** imagines where every legal move leads,
* the opponent's replies are imagined too, assuming the opponent picks
  the reply that is worst for us (minimax),
* the **critic** judges the imagined positions at the end,
* the move with the best worst case is played.

Nothing is looked up: the latents along the way are the predictor's
imagination. The rules engine only acts as the referee. It lists the
legal moves, says whose turn it is and whether the game is over: won,
or drawn by the official rules (a position for the third time, 50
moves without a mill). A draw is worth one half. The world model
cannot learn the draw rules itself, because they depend on the course
of the game, and it only ever sees the current position.

The search is alpha-beta: it finds the same best move as plain
minimax, but skips replies that cannot change the decision. The critic
orders the moves, the most promising first, so that more can be
skipped.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .critic import Critic
from .encoding import action_to_id, encode_state
from .game import Action, GameState, Player, legal_actions
from .model import JEPAWorldModel
from .referee import Referee

# Values are from the searching player's point of view. The critic's
# judgements lie between 0 and 1. The referee's verdicts lie outside,
# so a certain win beats every hopeful position. A win one action
# sooner (or a loss one action later) is worth PER_ACTION more.
WIN = 2.0
LOSS = -1.0
DRAW = 0.5
PER_ACTION = 1e-3
# Moves within this of the best count as equally good.
TIE = 1e-9


@dataclass
class _Child:
    """A legal action in a searched position and what is known of it."""

    action: Action
    latent: torch.Tensor  # the imagined position after the action
    # The referee's verdict, the critic's judgement where the lookahead
    # ends, or (if turns_left > 0) the critic's estimate for ordering.
    value: float
    turns_left: int  # > 0: needs a deeper search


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
    def choose(
        self, state: GameState, referee: Referee | None = None
    ) -> Action:
        # Search with a copy: the game's own referee stays untouched.
        referee = Referee(state) if referee is None else referee.copy()
        me = state.to_move
        root = self.root_latent(state)
        children = self._children(referee, root, self.lookahead_turns, me, 0)
        _order(children, maximizing=True)
        best = -math.inf
        values = []
        for child in children:
            value = child.value
            if child.turns_left:
                # A window just below the best so far: moves as good as
                # the best get exact values, so ties are broken fairly.
                value = self._deeper(
                    referee, child, me, best - TIE, math.inf, 0
                )
            values.append(value)
            best = max(best, value)
        candidates = [
            child.action
            for child, value in zip(children, values, strict=True)
            if value >= best - TIE
        ]
        return candidates[self._rng.integers(len(candidates))]

    def root_latent(self, state: GameState) -> torch.Tensor:
        """Perception: the encoder's view of the real position."""
        return self.world_model.encoder(self._features(state))[0]

    def _search(
        self,
        referee: Referee,
        latent: torch.Tensor,
        turns_left: int,
        me: Player,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        """Alpha-beta value of the referee's position for ``me``."""
        maximizing = referee.state.to_move is me
        children = self._children(referee, latent, turns_left, me, ply)
        _order(children, maximizing)
        best = -math.inf if maximizing else math.inf
        for child in children:
            value = child.value
            if child.turns_left:
                value = self._deeper(referee, child, me, alpha, beta, ply)
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                break  # the other side will not allow this line
        return best

    def _deeper(
        self,
        referee: Referee,
        child: _Child,
        me: Player,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        referee.play(child.action)
        try:
            return self._search(
                referee,
                child.latent,
                child.turns_left,
                me,
                alpha,
                beta,
                ply + 1,
            )
        finally:
            referee.undo()

    def _children(
        self,
        referee: Referee,
        latent: torch.Tensor,
        turns_left: int,
        me: Player,
        ply: int,
    ) -> list[_Child]:
        """All legal actions of the referee's position, imagined at once.

        The referee says whose turn it is next and whether the game is
        over; everything else about the positions is imagined.
        """
        state = referee.state
        actions = legal_actions(state)
        imagined = self.child_latents(referee, latent, actions)
        judged = self._judge(imagined, me)
        children = []
        for index, action in enumerate(actions):
            child = referee.play(action)
            verdict = _verdict(referee, me, ply + 1)
            turns = turns_left - (child.to_move is not state.to_move)
            referee.undo()
            if verdict is not None:
                value, turns = verdict, 0
            else:
                value = judged[index]
            children.append(_Child(action, imagined[index], value, turns))
        return children

    def child_latents(
        self,
        referee: Referee,
        latent: torch.Tensor,
        actions: Sequence[Action],
    ) -> torch.Tensor:
        """The predictor's imagination of where each action leads."""
        player = referee.state.to_move
        action_ids = torch.tensor(
            [action_to_id(a, player) for a in actions], device=self.device
        )
        start = latent.expand(len(actions), -1)
        return self.world_model.predictor(start, action_ids)

    def _judge(self, latents: torch.Tensor, me: Player) -> list[float]:
        white_score = self.critic.white_score(latents)
        values = white_score if me is Player.WHITE else 1.0 - white_score
        return values.tolist()

    def _features(self, state: GameState) -> torch.Tensor:
        features = torch.from_numpy(encode_state(state))
        return features.to(self.device).unsqueeze(0)


def _order(children: list[_Child], maximizing: bool) -> None:
    """Settled values first, then the most promising for the side to
    move: good moves early let alpha-beta skip more."""
    sign = -1.0 if maximizing else 1.0
    children.sort(key=lambda c: (c.turns_left > 0, sign * c.value))


def _verdict(referee: Referee, me: Player, ply: int) -> float | None:
    """The referee's verdict for ``me``, if the game is over."""
    result = referee.winner()
    if result is not None:
        if result is me:
            return WIN - PER_ACTION * ply
        return LOSS + PER_ACTION * ply
    if referee.draw_reason() is not None:
        return DRAW
    return None
