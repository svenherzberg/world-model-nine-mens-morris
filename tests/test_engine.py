from __future__ import annotations

import numpy as np

from conftest import make_state
from morris_world_model.engine import AlphaBetaOpponent, evaluate
from morris_world_model.game import (
    EMPTY,
    Action,
    ActionKind,
    GameState,
    Player,
    initial_state,
    legal_actions,
)
from morris_world_model.match import play_game
from morris_world_model.opponents import RandomOpponent


def _swap_colours(state: GameState) -> GameState:
    board = tuple(
        EMPTY if cell == EMPTY else Player(cell).opponent
        for cell in state.board
    )
    white, black = state.in_hand
    return GameState(board, state.to_move.opponent, (black, white))


def test_evaluation_is_symmetric() -> None:
    state = make_state(white=[0, 1, 4, 9], black=[2, 14], in_hand=(3, 5))
    assert evaluate(state) == -evaluate(_swap_colours(state))
    assert evaluate(initial_state()) == 0


def test_plays_a_legal_move() -> None:
    state = initial_state()
    assert AlphaBetaOpponent(depth=2, seed=0).choose(state) in legal_actions(
        state
    )


def test_takes_a_winning_move() -> None:
    # 14 -> 2 closes the mill 0-1-2; taking one of Black's three
    # stones then wins the game.
    state = make_state(white=[0, 1, 14, 21], black=[10, 12, 19])
    engine = AlphaBetaOpponent(depth=1, seed=0)
    assert engine.choose(state) == Action(ActionKind.MOVE, 2, 14)


def test_blocks_a_mill_threat() -> None:
    # Black threatens to close 0-1-2; White has nothing better to do.
    state = make_state(white=[9], black=[0, 1], in_hand=(8, 7))
    engine = AlphaBetaOpponent(depth=2, seed=0)
    assert engine.choose(state) == Action(ActionKind.PLACE, 2)


def test_beats_random_moves() -> None:
    engine = AlphaBetaOpponent(depth=1, seed=0)
    for seed in range(4):
        assert play_game(engine, RandomOpponent(seed=seed)) is Player.WHITE


def test_epsilon_makes_games_vary() -> None:
    first = [
        AlphaBetaOpponent(depth=1, epsilon=0.5, seed=s).choose(initial_state())
        for s in range(8)
    ]
    assert len(set(first)) > 1
    assert np.isfinite(evaluate(initial_state()))
