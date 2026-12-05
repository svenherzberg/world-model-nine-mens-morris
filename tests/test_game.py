from __future__ import annotations

import numpy as np

from conftest import make_state
from morris_world_model.data import play_random_game
from morris_world_model.game import (
    ADJACENT,
    MILLS,
    MILLS_THROUGH,
    NUM_POINTS,
    PIECES_PER_PLAYER,
    Action,
    ActionKind,
    Player,
    apply_action,
    initial_state,
    legal_actions,
    removable_points,
    winner,
)


def test_board_geometry() -> None:
    assert len(MILLS) == 16
    assert all(len(MILLS_THROUGH[p]) == 2 for p in range(NUM_POINTS))
    edges = {(a, b) for a in range(NUM_POINTS) for b in ADJACENT[a] if a < b}
    assert len(edges) == 32
    for point, neighbours in enumerate(ADJACENT):
        assert 2 <= len(neighbours) <= 4
        assert all(point in ADJACENT[n] for n in neighbours)


def test_initial_state_allows_placing_everywhere() -> None:
    state = initial_state()
    actions = legal_actions(state)
    assert state.to_move is Player.WHITE
    assert len(actions) == NUM_POINTS
    assert all(a.kind is ActionKind.PLACE for a in actions)
    assert winner(state) is None


def test_placing_switches_player_and_uses_hand() -> None:
    state = apply_action(initial_state(), Action(ActionKind.PLACE, 4))
    assert state.board[4] == Player.WHITE
    assert state.to_move is Player.BLACK
    assert state.in_hand == (PIECES_PER_PLAYER - 1, PIECES_PER_PLAYER)


def test_closing_a_mill_requires_a_removal() -> None:
    state = make_state(white=[0, 1], black=[9, 10], in_hand=(7, 7))
    state = apply_action(state, Action(ActionKind.PLACE, 2))
    assert state.must_remove
    assert state.to_move is Player.WHITE

    actions = legal_actions(state)
    assert {a.kind for a in actions} == {ActionKind.REMOVE}
    assert sorted(a.target for a in actions) == [9, 10]

    state = apply_action(state, Action(ActionKind.REMOVE, 9))
    assert state.board[9] == 0
    assert state.to_move is Player.BLACK
    assert not state.must_remove


def test_pieces_in_mills_are_protected() -> None:
    board = make_state(white=[], black=[0, 1, 2, 5]).board
    assert removable_points(board, Player.BLACK) == [5]


def test_pieces_in_mills_can_be_removed_if_all_are_in_mills() -> None:
    board = make_state(white=[], black=[0, 1, 2]).board
    assert removable_points(board, Player.BLACK) == [0, 1, 2]


def test_moves_go_to_adjacent_empty_points() -> None:
    state = make_state(white=[0, 4, 13, 22], black=[1, 9, 19, 14])
    targets = {
        (a.origin, a.target)
        for a in legal_actions(state)
        if a.kind is ActionKind.MOVE
    }
    assert targets == {
        (4, 3),
        (4, 5),
        (4, 7),
        (13, 5),
        (13, 12),
        (13, 20),
        (22, 21),
        (22, 23),
    }


def test_player_with_three_pieces_may_fly() -> None:
    state = make_state(white=[0, 4, 13], black=[1, 9, 19, 14])
    empty = NUM_POINTS - 7
    assert len(legal_actions(state)) == 3 * empty


def test_player_with_two_pieces_loses() -> None:
    state = make_state(white=[0, 4], black=[1, 9, 19], to_move=Player.BLACK)
    assert winner(state) is Player.BLACK


def test_blocked_player_loses() -> None:
    state = make_state(white=[0, 2, 21, 23], black=[1, 9, 14, 22])
    assert legal_actions(state) == []
    assert winner(state) is Player.BLACK


def test_random_games_respect_the_rules() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        steps = play_random_game(rng, max_plies=300)
        for state, action, next_state in steps:
            assert action in legal_actions(state)
            for player in Player:
                assert 0 <= next_state.hand(player) <= PIECES_PER_PLAYER
                on_board = len(next_state.points_of(player))
                assert on_board + next_state.hand(player) <= 9
        last_state = steps[-1][2]
        assert len(steps) == 300 or winner(last_state) is not None
