"""Choice of the PyTorch device."""

from __future__ import annotations

import torch


def resolve_device(name: str) -> torch.device:
    """``auto`` picks CUDA if available, otherwise the CPU.

    The model is small enough that the CPU is usually as fast as Apple's
    MPS backend; pass ``mps`` explicitly to try it.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
