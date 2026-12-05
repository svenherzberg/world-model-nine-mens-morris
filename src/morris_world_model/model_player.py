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

Where the lookahead ends, the critic has to judge a position as it
stands, even if a stone can be taken on the very next move: the
horizon effect. With ``quiescence_turns`` the search looks further
there, but only along moves that close a mill, as chess engines do
with captures. Which moves close a mill the player learns the same
way as everything else in the search: the referee says the same
player moves again.

The search needs no PyTorch: it reaches its networks through three
calls (``Networks``), answered by ``torch_networks.TorchNetworks`` or,
without PyTorch, by ``numpy_networks.NumpyNetworks``, e.g. in the
browser.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .encoding import action_to_id, encode_state
from .game import Action, GameState, Player, legal_actions
from .referee import Referee

# A latent vector or a batch of them, as the networks represent it
# (a PyTorch tensor or a numpy array); the search only indexes them.
Latents = Any


class Networks(Protocol):
    """What the search asks of the world model and the critic."""

    def perceive(self, features: np.ndarray) -> Latents:
        """The encoder's latent of one encoded position."""
        ...

    def imagine(self, latent: Latents, action_ids: Sequence[int]) -> Latents:
        """One imagined latent per action, all from the same latent."""
        ...

    def white_score(self, latents: Latents) -> list[float]:
        """The critic's expected score for White, one per latent."""
        ...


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
    latent: Latents  # the imagined position after the action
    # The referee's verdict, the critic's judgement where the lookahead
    # ends, or (if turns_left > 0) the critic's estimate for ordering.
    value: float
    turns_left: int  # > 0: needs a deeper search
    final: bool = False  # the referee's verdict: the game is over


class ModelOpponent:
    name = "model"

    def __init__(
        self,
        networks: Networks,
        lookahead_turns: int = 2,
        seed: int | None = None,
        quiescence_turns: int = 0,
    ):
        """``lookahead_turns``: own turn plus the opponent's reply = 2.

        A turn can hold two actions: a move that closes a mill and the
        removal that follows. ``quiescence_turns``: how many turns of
        mills beyond the lookahead may be imagined, 0 = none.
        """
        self.networks = networks
        self.lookahead_turns = lookahead_turns
        self.quiescence_turns = quiescence_turns
        self._rng = np.random.default_rng(seed)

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
            # A window just below the best so far: moves as good as the
            # best get exact values, so ties are broken fairly.
            value = self._child_value(
                referee,
                child,
                me,
                best - TIE,
                math.inf,
                0,
                self.quiescence_turns,
            )
            values.append(value)
            best = max(best, value)
        candidates = [
            child.action
            for child, value in zip(children, values, strict=True)
            if value >= best - TIE
        ]
        return candidates[self._rng.integers(len(candidates))]

    def root_latent(self, state: GameState) -> Latents:
        """Perception: the encoder's view of the real position."""
        return self.networks.perceive(encode_state(state))

    def _search(
        self,
        referee: Referee,
        latent: Latents,
        turns_left: int,
        me: Player,
        alpha: float,
        beta: float,
        ply: int,
        quiescence: int,
    ) -> float:
        """Alpha-beta value of the referee's position for ``me``."""
        maximizing = referee.state.to_move is me
        children = self._children(referee, latent, turns_left, me, ply)
        _order(children, maximizing)
        best = -math.inf if maximizing else math.inf
        for child in children:
            value = self._child_value(
                referee, child, me, alpha, beta, ply, quiescence
            )
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                break  # the other side will not allow this line
        return best

    def _child_value(
        self,
        referee: Referee,
        child: _Child,
        me: Player,
        alpha: float,
        beta: float,
        ply: int,
        quiescence: int,
    ) -> float:
        """The child's value: settled, searched deeper or quiesced."""
        if child.final or (child.turns_left == 0 and quiescence == 0):
            return child.value
        referee.play(child.action)
        try:
            if child.turns_left:
                return self._search(
                    referee,
                    child.latent,
                    child.turns_left,
                    me,
                    alpha,
                    beta,
                    ply + 1,
                    quiescence,
                )
            return self._quiesce(
                referee, child, me, alpha, beta, ply + 1, quiescence
            )
        finally:
            referee.undo()

    def _quiesce(
        self,
        referee: Referee,
        leaf: _Child,
        me: Player,
        alpha: float,
        beta: float,
        ply: int,
        quiescence: int,
    ) -> float:
        """A leaf's value, looking further only where a mill can close.

        The side to move may also play a quiet move instead, so the
        critic's judgement of the leaf stands as a floor (for ``me``)
        or ceiling (for the opponent).
        """
        stand = leaf.value
        maximizing = referee.state.to_move is me
        if maximizing:
            alpha = max(alpha, stand)
        else:
            beta = min(beta, stand)
        if alpha >= beta:
            return stand
        actions = [
            a for a in legal_actions(referee.state) if referee.moves_again(a)
        ]
        if not actions:
            return stand
        children = self._children(
            referee, leaf.latent, 1, me, ply, actions=actions
        )
        _order(children, maximizing)
        best = stand
        for child in children:
            value = self._child_value(
                referee, child, me, alpha, beta, ply, quiescence - 1
            )
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    def _children(
        self,
        referee: Referee,
        latent: Latents,
        turns_left: int,
        me: Player,
        ply: int,
        actions: Sequence[Action] | None = None,
    ) -> list[_Child]:
        """Legal actions of the referee's position (default: all),
        imagined at once.

        The referee says whose turn it is next and whether the game is
        over; everything else about the positions is imagined.
        """
        state = referee.state
        if actions is None:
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
                children.append(
                    _Child(action, imagined[index], verdict, 0, final=True)
                )
            else:
                children.append(
                    _Child(action, imagined[index], judged[index], turns)
                )
        return children

    def child_latents(
        self,
        referee: Referee,
        latent: Latents,
        actions: Sequence[Action],
    ) -> Latents:
        """The predictor's imagination of where each action leads."""
        player = referee.state.to_move
        ids = [action_to_id(action, player) for action in actions]
        return self.networks.imagine(latent, ids)

    def _judge(self, latents: Latents, me: Player) -> list[float]:
        white_score = self.networks.white_score(latents)
        if me is Player.WHITE:
            return white_score
        return [1.0 - score for score in white_score]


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
