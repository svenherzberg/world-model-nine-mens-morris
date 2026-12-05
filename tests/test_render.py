from __future__ import annotations

from conftest import make_state
from morris_world_model.game import Action, ActionKind, Player
from morris_world_model.render import (
    describe_actions,
    render_board,
    render_state,
    side_by_side,
)


def test_render_board_places_pieces_in_point_order() -> None:
    state = make_state(white=[0], black=[23])
    lines = render_board(state.board).splitlines()
    assert len(lines) == 13
    assert lines[0].startswith("W")
    assert lines[-1].endswith("B")
    assert render_board(state.board).count("+") == 22


def test_render_state_shows_status() -> None:
    state = make_state(white=[], black=[], to_move=Player.BLACK)
    assert render_state(state).splitlines()[-1].startswith("Black to move")


def test_side_by_side_aligns_columns() -> None:
    combined = side_by_side("ab\nc", "x\ny\nz", gap=2)
    assert combined.splitlines() == ["ab  x", "c   y", "    z"]


def test_describe_actions_tracks_the_player() -> None:
    start = make_state(white=[], black=[], in_hand=(9, 9))
    actions = [Action(ActionKind.PLACE, 4), Action(ActionKind.PLACE, 7)]
    assert describe_actions(start, actions) == [
        "White places on 4",
        "Black places on 7",
    ]
