from __future__ import annotations

from collections import Counter

from conftest import make_state
from morris_world_model.game import Action, ActionKind, Player
from morris_world_model.referee import (
    TURNS_WITHOUT_MILL,
    DrawReason,
    Referee,
)

# White shuffles 0 <-> 9, Black 22 <-> 23: no mills, only repetitions.
SHUFFLE_START = make_state(
    white=[0, 1, 4, 13], black=[21, 22, 15, 17], to_move=Player.WHITE
)
SHUFFLE = [
    Action(ActionKind.MOVE, 9, 0),
    Action(ActionKind.MOVE, 23, 22),
    Action(ActionKind.MOVE, 0, 9),
    Action(ActionKind.MOVE, 22, 23),
]

# White closes the mill 0-1-2 with 14 -> 2; Black keeps three stones.
MILL_START = make_state(white=[0, 1, 14, 21], black=[10, 12, 19, 22])
CLOSE_MILL = Action(ActionKind.MOVE, 2, 14)
TAKE = Action(ActionKind.REMOVE, 10)


def test_a_new_game_is_not_over() -> None:
    referee = Referee()
    assert referee.seen[referee.state] == 1
    assert referee.draw_reason() is None
    assert not referee.is_over()


def test_the_third_repetition_is_a_draw() -> None:
    referee = Referee(SHUFFLE_START)
    for action in SHUFFLE + SHUFFLE[:3]:
        referee.play(action)
        assert not referee.is_over()
    referee.play(SHUFFLE[3])  # the start position for the third time
    assert referee.state == SHUFFLE_START
    assert referee.draw_reason() is DrawReason.REPETITION


def test_turns_without_a_mill_are_counted() -> None:
    referee = Referee(SHUFFLE_START)
    for action in SHUFFLE:
        referee.play(action)
    assert referee.turns_without_mill == 4


def test_a_mill_resets_the_count() -> None:
    referee = Referee(MILL_START)
    referee.turns_without_mill = 5
    referee.play(CLOSE_MILL)
    assert referee.state.must_remove
    assert referee.turns_without_mill == 5  # the turn is not over yet
    referee.play(TAKE)
    assert referee.turns_without_mill == 0
    assert not referee.is_over()


def test_fifty_moves_without_a_mill_are_a_draw() -> None:
    referee = Referee(SHUFFLE_START)
    referee.turns_without_mill = TURNS_WITHOUT_MILL - 2
    referee.play(SHUFFLE[0])
    assert not referee.is_over()
    referee.play(SHUFFLE[1])
    assert referee.draw_reason() is DrawReason.NO_MILL


def test_undo_restores_everything() -> None:
    referee = Referee(MILL_START)
    referee.play(CLOSE_MILL)
    referee.play(TAKE)
    referee.undo()
    referee.undo()
    assert referee.state == MILL_START
    assert referee.seen == Counter([MILL_START])
    assert referee.turns_without_mill == 0


def test_a_copy_is_independent() -> None:
    referee = Referee(SHUFFLE_START)
    twin = referee.copy()
    twin.play(SHUFFLE[0])
    assert referee.state == SHUFFLE_START
    assert referee.seen == Counter([SHUFFLE_START])
    assert twin.turns_without_mill == 1


def test_the_referee_says_when_a_player_moves_again() -> None:
    referee = Referee(MILL_START)
    assert referee.moves_again(CLOSE_MILL)
    assert not referee.moves_again(Action(ActionKind.MOVE, 9, 21))
    assert referee.state == MILL_START  # nothing changed
