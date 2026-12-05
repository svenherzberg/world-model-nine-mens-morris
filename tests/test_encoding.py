from __future__ import annotations

import numpy as np

from morris_world_model.data import play_random_game
from morris_world_model.encoding import (
    NUM_ACTIONS,
    STATE_DIM,
    action_to_id,
    decode_state,
    encode_state,
    id_to_action,
)
from morris_world_model.game import (
    NUM_POINTS,
    Action,
    ActionKind,
    Player,
    initial_state,
)


def test_action_ids_round_trip() -> None:
    for action_id in range(NUM_ACTIONS):
        action, player = id_to_action(action_id)
        assert action_to_id(action, player) == action_id


def test_action_ids_depend_on_the_player() -> None:
    action = Action(ActionKind.PLACE, 4)
    assert action_to_id(action, Player.WHITE) != action_to_id(
        action, Player.BLACK
    )


def test_initial_state_encoding() -> None:
    features = encode_state(initial_state())
    assert features.shape == (STATE_DIM,)
    assert features.dtype == np.float32
    board = features[: NUM_POINTS * 3].reshape(NUM_POINTS, 3)
    assert (board.sum(axis=1) == 1).all()
    assert (board[:, 0] == 1).all()  # every point is empty


def test_states_round_trip() -> None:
    rng = np.random.default_rng(1)
    for _ in range(5):
        for state, _, next_state in play_random_game(rng, max_plies=200):
            assert decode_state(encode_state(state)) == state
            assert decode_state(encode_state(next_state)) == next_state
