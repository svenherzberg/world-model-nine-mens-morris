"""The networks the model player needs, in plain numpy.

The same computations as the PyTorch modules in ``model.py`` and
``critic.py``, on weights exported with
``torch_networks.export_numpy``. Nothing here needs PyTorch, so the
model player also runs where only numpy is available: in the browser,
with Python compiled to WebAssembly (Pyodide).

The arrays keep PyTorch's names, e.g. ``encoder.net.0.weight``. An MLP
from ``model._mlp`` is: 0 Linear, 1 LayerNorm, 2 GELU, 3 Linear,
4 LayerNorm, 5 GELU, 6 Linear. The critic is: 0 Linear, 1 GELU,
2 Linear.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

LAYER_NORM_EPS = 1e-5  # PyTorch's default


class NumpyNetworks:
    """Answers the search's three calls (``model_player.Networks``)."""

    def __init__(self, arrays: Mapping[str, np.ndarray]):
        self._arrays = {
            name: np.asarray(array, dtype=np.float32)
            for name, array in arrays.items()
        }

    @classmethod
    def load(cls, path: Path | str) -> NumpyNetworks:
        with np.load(path) as data:
            return cls({name: data[name] for name in data.files})

    def perceive(self, features: np.ndarray) -> np.ndarray:
        """The encoder's latent of one encoded position."""
        inputs = np.asarray(features, dtype=np.float32)[np.newaxis]
        return self._mlp("encoder.net", inputs)[0]

    def imagine(
        self, latent: np.ndarray, action_ids: Sequence[int]
    ) -> np.ndarray:
        """One imagined latent per action, all from the same latent."""
        ids = np.asarray(action_ids, dtype=np.int64)
        embedded = self._arrays["predictor.action_embedding.weight"][ids]
        start = np.broadcast_to(latent, (len(ids), latent.shape[-1]))
        inputs = np.concatenate([start, embedded], axis=1)
        # The predictor learns the change of the latent, as in model.py.
        return start + self._mlp("predictor.net", inputs)

    def white_score(self, latents: np.ndarray) -> list[float]:
        """The critic's expected score for White, one per latent."""
        hidden = gelu(self._linear("critic.net.0", latents))
        logits = self._linear("critic.net.2", hidden)[:, 0]
        return (1.0 / (1.0 + np.exp(-logits))).tolist()

    def _mlp(self, prefix: str, x: np.ndarray) -> np.ndarray:
        for linear, norm in ((0, 1), (3, 4)):
            x = self._linear(f"{prefix}.{linear}", x)
            x = gelu(self._layer_norm(f"{prefix}.{norm}", x))
        return self._linear(f"{prefix}.6", x)

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        weight = self._arrays[f"{name}.weight"]
        return x @ weight.T + self._arrays[f"{name}.bias"]

    def _layer_norm(self, name: str, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        normed = (x - mean) / np.sqrt(variance + LAYER_NORM_EPS)
        return (
            normed * self._arrays[f"{name}.weight"]
            + self._arrays[f"{name}.bias"]
        )


def gelu(x: np.ndarray) -> np.ndarray:
    """PyTorch's exact GELU, x * Phi(x), with Phi from :func:`erf`."""
    return (0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))).astype(np.float32)


def erf(x: np.ndarray) -> np.ndarray:
    """The error function, to within 1.5e-7 (Abramowitz and Stegun,
    7.1.26): numpy has none, and scipy would be a heavy download for
    the browser."""
    x = np.asarray(x, dtype=np.float64)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(x))
    poly = t * (
        0.254829592
        + t
        * (
            -0.284496736
            + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))
        )
    )
    return np.sign(x) * (1.0 - poly * np.exp(-x * x))
