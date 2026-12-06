"""Planning on two levels: subgoals from the macro model, moves below.

The flat planner ranks every candidate by its distance to the goal.
Twelve moves ahead, that distance says little about the first moves.
The hierarchical planner splits the horizon into segments of four
moves:

1. **Subgoals (coarse level).** It searches over macro actions with
   the cross-entropy method (CEM): sample sequences of macro actions,
   jump with the macro model, keep the samples that land closest to
   the goal, sample again around them. The latents after the first
   jumps of the best sample are the subgoals.
2. **Moves (fine level).** The beam search ranks the candidates of
   each segment by their distance to that segment's subgoal, the last
   segment by the distance to the goal itself.

Optionally (``reanchor``) the latent at every segment end is imagined
anew by one macro jump from the segment start instead of four single
steps, so that errors add up over three jumps instead of twelve steps.

Moves still come from the rules engine's list of legal moves; where
they lead is imagined, on both levels.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from .encoding import action_to_id
from .game import Action, GameState, apply_action
from .hierarchy import MacroModel
from .model import JEPAWorldModel
from .planning import _CHUNK, BeamSearchPlanner, Plan, _Node


class HierarchicalPlanner(BeamSearchPlanner):
    def __init__(
        self,
        model: JEPAWorldModel,
        macro: MacroModel,
        beam_width: int,
        device: torch.device | str,
        merge_radius: float = 0.0,
        subgoals: bool = True,
        reanchor: bool = False,
        samples: int = 1024,
        elites: int = 64,
        iterations: int = 10,
        seed: int = 0,
    ):
        super().__init__(model, beam_width, device, merge_radius)
        self.macro = macro.eval()
        self.subgoals = subgoals
        self.anchor_every = macro.steps if reanchor else 0
        self.samples = samples
        self.elites = elites
        self.iterations = iterations
        self.seed = seed

    @torch.no_grad()
    def plan(
        self,
        start: GameState,
        goal: GameState,
        horizon: int,
        trace_size: int = 0,
        targets: Sequence[torch.Tensor] | None = None,
    ) -> Plan:
        steps = self.macro.steps
        if (
            targets is None
            and self.subgoals
            and horizon > steps
            and horizon % steps == 0
        ):
            targets = self.subgoal_targets(start, goal, horizon)
        return super().plan(start, goal, horizon, trace_size, targets)

    @torch.no_grad()
    def subgoal_targets(
        self, start: GameState, goal: GameState, horizon: int
    ) -> list[torch.Tensor]:
        """One target latent per depth: the subgoal of its segment."""
        steps = self.macro.steps
        segments = horizon // steps
        start_latent = self.model.encoder(self._features(start))
        goal_latent = self.model.encode_target(self._features(goal))[0]
        path = self._cem(start_latent, goal_latent, segments)
        subgoals = [*path[: segments - 1], goal_latent]
        return [
            subgoals[(depth - 1) // steps] for depth in range(1, horizon + 1)
        ]

    def _cem(
        self, start: torch.Tensor, goal: torch.Tensor, segments: int
    ) -> list[torch.Tensor]:
        """Macro actions whose jumps end closest to ``goal``.

        Returns the latent after every jump of the best sample.
        """
        prior_mean = self.macro.macro_mean.expand(segments, -1)
        prior_std = self.macro.macro_std.expand(segments, -1)
        low, high = prior_mean - 3 * prior_std, prior_mean + 3 * prior_std
        mean, std = prior_mean.clone(), prior_std.clone()
        generator = torch.Generator().manual_seed(self.seed)
        best_path: list[torch.Tensor] = []
        for _ in range(self.iterations):
            noise = torch.randn(
                (self.samples, *mean.shape), generator=generator
            ).to(mean.device)
            macros = torch.clamp(mean + std * noise, low, high)
            current = start.expand(self.samples, -1)
            path = []
            for segment in range(segments):
                current = self.macro.predict(current, macros[:, segment])
                path.append(current)
            costs = torch.linalg.vector_norm(current - goal, dim=1)
            elite = torch.topk(costs, self.elites, largest=False).indices
            mean = macros[elite].mean(dim=0)
            floor = 0.05 * float(prior_std.min())
            std = macros[elite].std(dim=0).clamp_min(floor)
            best = int(elite[0])
            best_path = [latents[best] for latents in path]
        return best_path

    def _reimagine(
        self,
        candidates: list[tuple[_Node, Action]],
        action_ids: torch.Tensor,
    ) -> torch.Tensor:
        steps = self.macro.steps
        nodes = list({id(node): node for node, _ in candidates}.values())
        row = {id(node): index for index, node in enumerate(nodes)}
        anchors = torch.stack([_anchor(node) for node in nodes])
        history = torch.tensor(
            [node.ids[len(node.ids) - (steps - 1) :] for node in nodes],
            device=action_ids.device,
        ).reshape(len(nodes), steps - 1)
        rows = torch.tensor(
            [row[id(node)] for node, _ in candidates],
            device=action_ids.device,
        )
        moves = torch.cat([history[rows], action_ids.unsqueeze(1)], dim=1)
        return torch.cat(
            [
                self.macro.jump(
                    anchors[rows[start : start + _CHUNK]],
                    moves[start : start + _CHUNK],
                )
                for start in range(0, len(candidates), _CHUNK)
            ]
        )

    @torch.no_grad()
    def imagined_distance(
        self, start: GameState, actions: Iterable[Action], goal: GameState
    ) -> float:
        """As the search imagines it: with jumps at segment ends."""
        if not self.anchor_every:
            return super().imagined_distance(start, actions, goal)
        steps = self.macro.steps
        latent = self.model.encoder(self._features(start))
        anchor = latent
        ids: list[int] = []
        state = start
        for action in actions:
            ids.append(action_to_id(action, state.to_move))
            latent = self.model.predictor(
                latent, torch.tensor(ids[-1:], device=self.device)
            )
            state = apply_action(state, action)
            if len(ids) % steps == 0:
                moves = torch.tensor([ids[-steps:]], device=self.device)
                latent = self.macro.jump(anchor, moves)
                anchor = latent
        goal_latent = self.model.encode_target(self._features(goal))
        return float(torch.linalg.vector_norm(latent[0] - goal_latent[0]))


def _anchor(node: _Node) -> torch.Tensor:
    assert node.anchor is not None, "every node has a segment start"
    return node.anchor
