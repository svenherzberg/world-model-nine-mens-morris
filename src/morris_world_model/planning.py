"""Planning in latent space.

Given a start and a goal position, the planner searches for the move
sequence whose *imagined* outcome is closest to the goal:

    latent    = encoder(start)
    latent    = predictor(latent, move)   # once per move
    cost      = || latent - target_encoder(goal) ||

The rules engine is only asked which moves are legal and who makes
them. Where a move leads is never looked up: it is imagined by the
world model.

Different move orders often lead to the same position. With
``merge_radius > 0`` the planner keeps only one of several candidates
whose imagined positions lie that close together, so the beam holds
more different positions. It decides this in latent space, from what
it imagines, not from the real board.

Both players' moves are planned. The planner answers "how do I get from
this position to that one?", not "how do I beat an opponent?".
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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
    # Search statistics, summed over all depths.
    beam_slots: int = 0  # nodes kept in the beam
    # Kept nodes whose real position another kept node already has.
    # Measured for the report only; the search never sees it.
    duplicate_slots: int = 0
    merged: int = 0  # candidates dropped by ``merge_radius``


@dataclass(frozen=True)
class _Node:
    state: GameState  # follows along only to list the legal moves
    latent: torch.Tensor  # imagined, never re-encoded from ``state``
    actions: tuple[Action, ...]
    ids: tuple[int, ...] = ()  # the actions as the model's action ids
    # Latent of the last segment start, for planners that re-imagine
    # whole segments (see hierarchical_planning).
    anchor: torch.Tensor | None = None


class BeamSearchPlanner:
    """Breadth-first search that keeps the ``beam_width`` best nodes.

    At every depth, all legal moves of all kept nodes are imagined in
    one batch, and the nodes closest to the goal are kept. The best
    node over all depths wins.

    Subclasses may rank by other targets per depth (subgoals) and
    re-imagine latents at segment ends (``anchor_every``).
    """

    anchor_every = 0  # segment length for _reimagine; 0: no segments

    def __init__(
        self,
        model: JEPAWorldModel,
        beam_width: int,
        device: torch.device | str,
        merge_radius: float = 0.0,
    ):
        self.model = model.eval()
        self.beam_width = beam_width
        self.device = device
        self.merge_radius = merge_radius

    @torch.no_grad()
    def plan(
        self,
        start: GameState,
        goal: GameState,
        horizon: int,
        trace_size: int = 0,
        targets: Sequence[torch.Tensor] | None = None,
    ) -> Plan:
        """Search up to ``horizon`` actions deep.

        With ``trace_size > 0``, the ``trace_size`` best candidates of
        every depth are kept in ``Plan.trace``, to show how the search
        ranks the sequences it imagines.

        ``targets`` (one latent per depth) ranks the candidates of each
        depth by their distance to that target instead of the goal,
        e.g. to subgoals. The plan is still the node closest to the
        goal.
        """
        goal_latent = self.model.encode_target(self._features(goal))[0]
        root_latent = self.model.encoder(self._features(start))[0]

        beam = [_Node(start, root_latent, (), anchor=root_latent)]
        best_actions: tuple[Action, ...] = ()
        best_distance = _distance(root_latent, goal_latent)
        trace: list[tuple[Candidate, ...]] = []
        beam_slots = duplicate_slots = merged = 0
        for depth in range(1, horizon + 1):
            candidates = [
                (node, action)
                for node in beam
                if winner(node.state) is None
                for action in legal_actions(node.state)
            ]
            if not candidates:
                break

            predicted, action_ids = self._imagine_step(beam, candidates)
            if self.anchor_every and depth % self.anchor_every == 0:
                predicted = self._reimagine(candidates, action_ids)
            goal_distances = torch.linalg.vector_norm(
                predicted - goal_latent, dim=1
            )
            if targets is None:
                distances = goal_distances
            else:
                distances = torch.linalg.vector_norm(
                    predicted - targets[depth - 1], dim=1
                )
            order = torch.argsort(distances)
            if self.merge_radius > 0:
                keep, dropped = keep_distinct(
                    order, predicted, self.beam_width, self.merge_radius
                )
                merged += dropped
            else:
                keep = order[: self.beam_width].tolist()

            at_anchor = self.anchor_every and depth % self.anchor_every == 0
            beam = []
            for index in keep:
                node, action = candidates[index]
                beam.append(
                    _Node(
                        state=apply_action(node.state, action),
                        latent=predicted[index],
                        actions=(*node.actions, action),
                        ids=(*node.ids, int(action_ids[index])),
                        anchor=predicted[index] if at_anchor else node.anchor,
                    )
                )
            beam_slots += len(beam)
            duplicate_slots += len(beam) - len({n.state for n in beam})

            if trace_size > 0:
                trace.append(
                    tuple(
                        Candidate(node.actions, float(distances[index]))
                        for node, index in zip(
                            beam[:trace_size], keep[:trace_size], strict=True
                        )
                    )
                )

            kept_goal = goal_distances[keep]
            nearest = int(torch.argmin(kept_goal))
            closest = float(kept_goal[nearest])
            if closest < best_distance:
                best_actions, best_distance = beam[nearest].actions, closest
        return Plan(
            best_actions,
            best_distance,
            tuple(trace),
            beam_slots,
            duplicate_slots,
            merged,
        )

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

    def _reimagine(
        self,
        candidates: list[tuple[_Node, Action]],
        action_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Latents of candidates at a segment end, imagined anew."""
        raise NotImplementedError

    def _imagine_step(
        self, beam: list[_Node], candidates: list[tuple[_Node, Action]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The predictor was trained on encoder latents, but here it is
        # also fed its own predictions. This works because the EMA
        # target encoder (whose space the predictions live in) stays
        # close to the encoder; errors still add up with every step.
        beam_latents = torch.stack([node.latent for node in beam])
        row = {id(node): index for index, node in enumerate(beam)}
        rows = torch.tensor(
            [row[id(node)] for node, _ in candidates], device=self.device
        )
        action_ids = torch.tensor(
            [
                action_to_id(action, node.state.to_move)
                for node, action in candidates
            ],
            device=self.device,
        )
        # In chunks, so that wide beams do not run out of memory.
        predicted = torch.cat(
            [
                self.model.predictor(
                    beam_latents[rows[start : start + _CHUNK]],
                    action_ids[start : start + _CHUNK],
                )
                for start in range(0, len(candidates), _CHUNK)
            ]
        )
        return predicted, action_ids

    def _features(self, state: GameState) -> torch.Tensor:
        features = torch.from_numpy(encode_state(state))
        return features.to(self.device).unsqueeze(0)


_CHUNK = 131_072  # candidates imagined per predictor call


def keep_distinct(
    order: torch.Tensor,
    latents: torch.Tensor,
    width: int,
    radius: float,
    block: int = 2048,
) -> tuple[list[int], int]:
    """Up to ``width`` indices from ``order``, no two closer than ``radius``.

    Goes through ``order`` (best first) and skips every candidate whose
    latent lies within ``radius`` of one kept before it. Returns the
    kept indices, still best first, and how many were skipped on the
    way. Works in blocks; inside a block a candidate is compared with
    every earlier one that is not too close to a kept one, which can
    skip a little more than one-by-one would.

    Comparing every candidate with every kept one costs about
    ``width ** 2`` distances per depth: cheap for a few thousand, slow
    for very wide beams.
    """
    kept: list[torch.Tensor] = []
    kept_latents = latents[:0]
    count = skipped = 0
    for start in range(0, len(order), block):
        indices = order[start : start + block]
        points = latents[indices]
        fresh = torch.ones(
            len(indices), dtype=torch.bool, device=latents.device
        )
        if count:
            nearest = torch.cdist(points, kept_latents).min(dim=1).values
            fresh &= nearest > radius
        close = torch.cdist(points, points) <= radius
        rank = torch.arange(len(indices), device=latents.device)
        earlier = rank.unsqueeze(1) > rank.unsqueeze(0)  # column earlier
        fresh &= ~(close & earlier & fresh.unsqueeze(0)).any(dim=1)

        positions = fresh.nonzero().flatten()[: width - count]
        if len(positions) == 0:
            skipped += len(indices)
            continue
        full = count + len(positions) == width
        end = int(positions[-1]) + 1 if full else len(indices)
        skipped += int((~fresh[:end]).sum())
        kept.append(indices[positions])
        kept_latents = torch.cat([kept_latents, points[positions]])
        count += len(positions)
        if count == width:
            break
    if not kept:
        return [], skipped
    return torch.cat(kept).tolist(), skipped


def _distance(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a - b))
