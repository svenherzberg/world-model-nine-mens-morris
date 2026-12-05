"""Local web server: play Nine Men's Morris against a computer opponent.

Standard library only. The page (``web/index.html``) talks to a small
JSON API:

* ``GET  /api/state``  the current game
* ``POST /api/new``    ``{"human": "white" | "black"}`` starts a game
* ``POST /api/move``   ``{"kind": ..., "origin": ..., "target": ...}``

One game at a time: this is a demo for one person at one laptop.
"""

from __future__ import annotations

import json
import logging
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import resources

from .game import Player
from .opponents import Opponent
from .session import GameSession, action_from_json

logger = logging.getLogger(__name__)


class GameServer(HTTPServer):
    """An HTTP server that owns one game session."""

    def __init__(
        self,
        address: tuple[str, int],
        make_opponent: Callable[[], Opponent],
    ):
        super().__init__(address, _Handler)
        self.make_opponent = make_opponent
        self.session = GameSession.start(make_opponent(), Player.WHITE)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        if isinstance(host, bytes):
            host = host.decode()
        return f"http://{host}:{port}/"


class _Handler(BaseHTTPRequestHandler):
    server: GameServer

    def do_GET(self) -> None:  # noqa: N802 (name given by http.server)
        if self.path in ("/", "/index.html"):
            page = resources.files(__package__).joinpath("web/index.html")
            self._send(HTTPStatus.OK, page.read_bytes(), "text/html")
        elif self.path == "/api/state":
            self._send_json(self.server.session.snapshot())
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        try:
            body = self._read_json()
            if self.path == "/api/new":
                human = Player[str(body.get("human", "white")).upper()]
                self.server.session = GameSession.start(
                    self.server.make_opponent(), human
                )
            elif self.path == "/api/move":
                self.server.session.play(action_from_json(body))
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
        except (KeyError, ValueError) as error:
            self._send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            return
        self._send_json(self.server.session.snapshot())

    def log_message(self, format: str, *args: object) -> None:
        logger.debug(format, *args)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    def _send_json(
        self, data: dict, status: HTTPStatus = HTTPStatus.OK
    ) -> None:
        body = json.dumps(data).encode()
        self._send(status, body, "application/json")

    def _send(
        self, status: HTTPStatus, body: bytes, content_type: str
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def serve(
    make_opponent: Callable[[], Opponent],
    port: int,
    open_browser: bool = True,
) -> None:
    server = GameServer(("127.0.0.1", port), make_opponent)
    logger.info("Play at %s (Ctrl+C to stop)", server.url)
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("stopped")
    finally:
        server.server_close()
