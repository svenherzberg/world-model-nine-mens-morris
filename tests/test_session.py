from __future__ import annotations

import json

import pytest

from conftest import make_state
from morris_world_model.game import Action, ActionKind, GameState, Player
from morris_world_model.opponents import RandomOpponent
from morris_world_model.referee import TURNS_WITHOUT_MILL, Referee
from morris_world_model.session import (
    GameSession,
    action_from_json,
    action_to_json,
)


def test_human_as_white_moves_first() -> None:
    session = GameSession.start(RandomOpponent(seed=0), Player.WHITE)
    snapshot = session.snapshot()
    assert snapshot["toMove"] == "white"
    assert len(snapshot["legal"]) == 24
    assert snapshot["lastActions"] == []


def test_opponent_answers_a_human_move() -> None:
    session = GameSession.start(RandomOpponent(seed=0), Player.WHITE)
    session.play(Action(ActionKind.PLACE, 4))
    snapshot = session.snapshot()
    assert snapshot["toMove"] == "white"
    assert snapshot["board"].count(Player.BLACK) == 1
    assert len(snapshot["lastActions"]) == 1


def test_opponent_opens_when_human_plays_black() -> None:
    session = GameSession.start(RandomOpponent(seed=0), Player.BLACK)
    assert session.snapshot()["board"].count(Player.WHITE) == 1


def test_illegal_actions_are_rejected() -> None:
    session = GameSession.start(RandomOpponent(seed=0), Player.WHITE)
    session.play(Action(ActionKind.PLACE, 4))
    with pytest.raises(ValueError):
        session.play(Action(ActionKind.PLACE, 4))  # occupied
    with pytest.raises(ValueError):
        session.play(Action(ActionKind.MOVE, 5, 4))  # still placing


def test_random_game_to_the_end() -> None:
    session = GameSession.start(RandomOpponent(seed=1), Player.WHITE)
    human = RandomOpponent(seed=2)
    while not session.is_over():
        session.play(human.choose(session.state))
    snapshot = session.snapshot()
    assert snapshot["winner"] is not None or snapshot["draw"]
    assert snapshot["legal"] == []
    json.dumps(snapshot)  # everything the browser gets is JSON


def test_action_json_round_trip() -> None:
    for action in [
        Action(ActionKind.PLACE, 3),
        Action(ActionKind.MOVE, 7, 4),
        Action(ActionKind.REMOVE, 9),
    ]:
        data = json.loads(json.dumps(action_to_json(action)))
        assert action_from_json(data) == action
    with pytest.raises(ValueError):
        action_from_json({"kind": "jump", "target": 1})


def test_history_lists_both_players() -> None:
    session = GameSession.start(RandomOpponent(seed=0), Player.BLACK)
    session.play(RandomOpponent(seed=3).choose(session.state))
    history = session.snapshot()["history"]
    assert [entry["player"] for entry in history] == [
        "white",
        "black",
        "white",
    ]
    assert all(entry["kind"] == "place" for entry in history)


class _Shuffler:
    """Moves White's stone 0 -> 9 -> 0 ...: forces a repetition."""

    name = "shuffler"

    def __init__(self) -> None:
        self.forth = True

    def choose(self, state: GameState, referee: object = None) -> Action:
        origin, target = (0, 9) if self.forth else (9, 0)
        self.forth = not self.forth
        return Action(ActionKind.MOVE, target, origin)


SHUFFLE_START = make_state(
    white=[0, 1, 4, 13], black=[21, 22, 15, 17], to_move=Player.WHITE
)


def test_third_repetition_is_a_draw() -> None:
    session = GameSession(_Shuffler(), Player.BLACK, Referee(SHUFFLE_START))
    session._let_opponent_play()
    # Black shuffles 22 <-> 23: the start position returns twice more.
    for origin, target in [(22, 23), (23, 22), (22, 23), (23, 22)]:
        assert not session.is_over()
        session.play(Action(ActionKind.MOVE, target, origin))
    snapshot = session.snapshot()
    assert snapshot["draw"] and snapshot["drawReason"] == "repetition"


def test_fifty_moves_without_a_mill_are_a_draw() -> None:
    referee = Referee(SHUFFLE_START)
    referee.turns_without_mill = TURNS_WITHOUT_MILL - 1
    session = GameSession(_Shuffler(), Player.BLACK, referee)
    session._let_opponent_play()  # White's 100th turn without a mill
    snapshot = session.snapshot()
    assert snapshot["draw"] and snapshot["drawReason"] == "no-mill"
    assert snapshot["legal"] == []
