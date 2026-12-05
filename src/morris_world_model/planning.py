"""Planning in latent space.

Given a start and a goal position, the planner searches for the move
sequence whose *imagined* outcome is closest to the goal:

    latent    = encoder(start)
    latent    = predictor(latent, move)   # once per move
    cost      = || latent - target_encoder(goal) ||

The rules engine is only asked which moves are legal and who makes
them. Where a move leads is never looked up: it is imagined by the
world model.

Both players' moves are planned. The planner answers "how do I get from
this position to that one?", not "how do I beat an opponent?".
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

from .encoding import action_to_id, encode_state
from .game import Action, GameState, apply_action, legal_actions, winner
from .model import JEPAWorldModel


@dataclass(frozen=True)
class Candidate:
    """A move sequence the planner imagined, with its distance to the goal."""

    actions: tuple[Action, ...]
    distance: float


@dataclass(frozen=True)
class Plan:
    actions: tuple[Action, ...]
    distance: float  # imagined latent distance to the goal
    # Best candidates per search depth, only recorded on request.
    trace: tuple[tuple[Candidate, ...], ...] = ()


@dataclass(frozen=True)
class _Node:
    state: GameState  # follows along only to list the legal moves
    latent: torch.Tensor  # imagined, never re-encoded from ``state``
    actions: tuple[Action, ...]


class BeamSearchPlanner:
    """Breadth-first search that keeps the ``beam_width`` best nodes.

    At every depth, all legal moves of all kept nodes are imagined in
    one batch, and the nodes closest to the goal are kept. The best
    node over all depths wins.
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        beam_width: int,
        device: torch.device | str,
    ):
        self.model = model.eval()
        self.beam_width = beam_width
        self.device = device

    @torch.no_grad()
    def plan(
        self,
        start: GameState,
        goal: GameState,
        horizon: int,
        trace_size: int = 0,
    ) -> Plan:
        """Search up to ``horizon`` actions deep.

        With ``trace_size > 0``, the ``trace_size`` best candidates of
        every depth are kept in ``Plan.trace``, to show how the search
        ranks the sequences it imagines.
        """
        goal_latent = self.model.encode_target(self._features(goal))[0]
        root_latent = self.model.encoder(self._features(start))[0]

        beam = [_Node(start, root_latent, ())]
        best_actions: tuple[Action, ...] = ()
        best_distance = _distance(root_latent, goal_latent)
        trace: list[tuple[Candidate, ...]] = []
        for _ in range(horizon):
            candidates = [
                (node, action)
                for node in beam
                if winner(node.state) is None
                for action in legal_actions(node.state)
            ]
            if not candidates:
                break

            predicted = self._imagine_step(candidates)
            distances = torch.linalg.vector_norm(
                predicted - goal_latent, dim=1
            )
            keep = torch.argsort(distances)[: self.beam_width].tolist()

            beam = []
            for index in keep:
                node, action = candidates[index]
                beam.append(
                    _Node(
                        state=apply_action(node.state, action),
                        latent=predicted[index],
                        actions=(*node.actions, action),
                    )
                )

            if trace_size > 0:
                trace.append(
                    tuple(
                        Candidate(node.actions, float(distances[index]))
                        for node, index in zip(
                            beam[:trace_size], keep[:trace_size], strict=True
                        )
                    )
                )

            closest = float(distances[keep[0]])
            if closest < best_distance:
                best_actions, best_distance = beam[0].actions, closest
        return Plan(best_actions, best_distance, tuple(trace))

    @torch.no_grad()
    def imagined_distance(
        self, start: GameState, actions: Iterable[Action], goal: GameState
    ) -> float:
        """Imagined distance to the goal after a given move sequence.

        Applied to a known solution, this shows how well the model
        imagines it. A small value for a wrong plan and a large value
        for the right one point to a modelling error.
        """
        latent = self.model.encoder(self._features(start))
        state = start  # the engine only tells whose turn it is
        for action in actions:
            action_id = torch.tensor(
                [action_to_id(action, state.to_move)], device=self.device
            )
            latent = self.model.predictor(latent, action_id)
            state = apply_action(state, action)
        goal_latent = self.model.encode_target(self._features(goal))
        return _distance(latent[0], goal_latent[0])

    @torch.no_grad()
    def encoded_distance(self, a: GameState, b: GameState) -> float:
        """Distance of two real positions in the target encoder's space.

        Nothing is imagined here. Close to zero for two different
        positions means the encoder cannot tell them apart.
        """
        latent_a = self.model.encode_target(self._features(a))
        latent_b = self.model.encode_target(self._features(b))
        return _distance(latent_a[0], latent_b[0])

    def _imagine_step(
        self, candidates: list[tuple[_Node, Action]]
    ) -> torch.Tensor:
        # The predictor was trained on encoder latents, but here it is
        # also fed its own predictions. This works because the EMA
        # target encoder (whose space the predictions live in) stays
        # close to the encoder; errors still add up with every step.
        latents = torch.stack([node.latent for node, _ in candidates])
        action_ids = torch.tensor(
            [
                action_to_id(action, node.state.to_move)
                for node, action in candidates
            ],
            device=self.device,
        )
        return self.model.predictor(latents, action_ids)

    def _features(self, state: GameState) -> torch.Tensor:
        features = torch.from_numpy(encode_state(state))
        return features.to(self.device).unsqueeze(0)


def _distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a - b))
