"""Transitions as PyTorch tensors, plus minibatching."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch

from .data import Transitions

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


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
