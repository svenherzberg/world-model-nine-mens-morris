"""The game of the browser demo: Python in the visitor's browser.

The demo page (GitHub Pages) has no server. It loads Python compiled
to WebAssembly (Pyodide), this package and the exported networks, and
hands every request of the page to :meth:`BrowserGame.handle`, which
answers as ``server.py`` would. The model player computes its moves
with numpy (``numpy_networks.py``): PyTorch does not run there.

Nothing is stored or sent anywhere: the game lives in the page.
"""

from __future__ import annotations

import json

from .api import GameApi
from .config import PlayConfig
from .model_player import ModelOpponent
from .numpy_networks import NumpyNetworks


class BrowserGame:
    def __init__(
        self,
        networks_path: str,
        lookahead: int = PlayConfig.lookahead_turns,
        quiescence: int = PlayConfig.quiescence_turns,
    ):
        networks = NumpyNetworks.load(networks_path)
        self.api = GameApi(
            lambda: ModelOpponent(
                networks, lookahead, quiescence_turns=quiescence
            )
        )

    def handle(self, path: str, body_json: str = "") -> str:
        """One request of the page: JSON in, JSON out.

        Errors come back as ``{"error": ...}``, as from the server.
        """
        try:
            body = json.loads(body_json) if body_json else None
            return json.dumps(self.api.handle(path, body))
        except (KeyError, ValueError, LookupError) as error:
            return json.dumps({"error": str(error) or type(error).__name__})
