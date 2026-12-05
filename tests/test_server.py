from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from morris_world_model.opponents import RandomOpponent
from morris_world_model.server import GameServer


@pytest.fixture
def server() -> Iterator[GameServer]:
    game_server = GameServer(("127.0.0.1", 0), lambda: RandomOpponent(seed=0))
    thread = threading.Thread(target=game_server.serve_forever, daemon=True)
    thread.start()
    yield game_server
    game_server.shutdown()
    game_server.server_close()


def _get(server: GameServer, path: str) -> bytes:
    with urllib.request.urlopen(server.url.rstrip("/") + path) as response:
        return response.read()


def _post(server: GameServer, path: str, body: dict) -> dict:
    request = urllib.request.Request(
        server.url.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def test_page_and_state_are_served(server: GameServer) -> None:
    assert b'<svg id="board"' in _get(server, "/")
    state = json.loads(_get(server, "/api/state"))
    assert state["toMove"] == "white" and len(state["legal"]) == 24


def test_a_move_gets_an_answer(server: GameServer) -> None:
    state = _post(server, "/api/move", {"kind": "place", "target": 4})
    assert state["board"][4] == 1
    assert len(state["history"]) == 2


def test_new_game_as_black(server: GameServer) -> None:
    state = _post(server, "/api/new", {"human": "black"})
    assert state["human"] == "black"
    assert len(state["history"]) == 1


def test_illegal_move_is_a_bad_request(server: GameServer) -> None:
    with pytest.raises(urllib.error.HTTPError) as error:
        _post(server, "/api/move", {"kind": "move", "origin": 1, "target": 2})
    assert error.value.code == 400
