"""Transitions as PyTorch tensors, plus minibatching."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch

from .data import Transitions, rollout_starts

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class RolloutBatch:
    states: torch.Tensor  # (batch, state_dim) start positions
    actions: torch.Tensor  # (batch, steps) actions played from there
    next_states: torch.Tensor  # (batch, steps, state_dim) after each one


@dataclass(frozen=True)
class RolloutTensors:
    """Windows of ``steps`` consecutive transitions from the same game."""

    states: torch.Tensor
    actions: torch.Tensor
    next_states: torch.Tensor
    starts: torch.Tensor  # first row of every window
    steps: int

    @classmethod
    def from_transitions(
        cls, transitions: Transitions, steps: int, device: torch.device
    ) -> RolloutTensors:
        starts = rollout_starts(transitions.game_ids, steps)
        return cls(
            states=torch.from_numpy(transitions.states).to(device),
            actions=torch.from_numpy(transitions.actions).to(device),
            next_states=torch.from_numpy(transitions.next_states).to(device),
            starts=torch.from_numpy(starts).to(device),
            steps=steps,
        )

    def __len__(self) -> int:
        return len(self.starts)

    def minibatches(
        self,
        batch_size: int,
        shuffle: bool = False,
        generator: torch.Generator | None = None,
    ) -> Iterator[RolloutBatch]:
        if shuffle:
            order = torch.randperm(len(self), generator=generator)
        else:
            order = torch.arange(len(self))
        order = order.to(self.starts.device)
        offsets = torch.arange(self.steps, device=self.starts.device)
        for start in range(0, len(self), batch_size):
            first = self.starts[order[start : start + batch_size]]
            rows = first[:, None] + offsets[None, :]  # (batch, steps)
            yield RolloutBatch(
                states=self.states[first],
                actions=self.actions[rows],
                next_states=self.next_states[rows],
            )


@dataclass(frozen=True)
class TransitionTensors:
    states: torch.Tensor
    actions: torch.Tensor
    next_states: torch.Tensor

    @classmethod
    def from_transitions(
        cls, transitions: Transitions, device: torch.device
    ) -> TransitionTensors:
        return cls(
            states=torch.from_numpy(transitions.states).to(device),
            actions=torch.from_numpy(transitions.actions).to(device),
            next_states=torch.from_numpy(transitions.next_states).to(device),
        )

    def __len__(self) -> int:
        return len(self.actions)

    def minibatches(
        self,
        batch_size: int,
        shuffle: bool = False,
        generator: torch.Generator | None = None,
    ) -> Iterator[Batch]:
        if shuffle:
            order = torch.randperm(len(self), generator=generator)
        else:
            order = torch.arange(len(self))
        order = order.to(self.actions.device)
        for start in range(0, len(self), batch_size):
            index = order[start : start + batch_size]
            yield (
                self.states[index],
                self.actions[index],
                self.next_states[index],
            )
