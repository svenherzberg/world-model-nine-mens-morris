"""The browser game's requests, apart from how they arrive.

``server.py`` receives them over HTTP from the page. In the browser
demo there is no server: the page hands them to Python running in the
browser itself (``browser.py``). Both answer with the same snapshots,
so the page works the same either way:

* ``/api/state``  the current game
* ``/api/new``    ``{"human": "white" | "black"}`` starts a game
* ``/api/move``   ``{"kind": ..., "origin": ..., "target": ...}``
"""

from __future__ import annotations

from collections.abc import Callable

from .game import Player
from .opponents import Opponent
from .session import GameSession, action_from_json


class GameApi:
    """One game at a time against opponents from ``make_opponent``."""

    def __init__(self, make_opponent: Callable[[], Opponent]):
        self.make_opponent = make_opponent
        self.session = GameSession.start(make_opponent(), Player.WHITE)

    def handle(self, path: str, body: dict | None = None) -> dict:
        """Carry out one request; the game's snapshot afterwards.

        Raises ``LookupError`` for an unknown path and ``ValueError``
        or ``KeyError`` for a request that cannot be carried out.
        """
        body = body or {}
        if path == "/api/new":
            human = Player[str(body.get("human", "white")).upper()]
            self.session = GameSession.start(self.make_opponent(), human)
        elif path == "/api/move":
            self.session.play(action_from_json(body))
        elif path != "/api/state":
            raise LookupError(path)
        return self.session.snapshot()
