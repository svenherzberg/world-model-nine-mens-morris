"""Tests for the world model as a player. Skipped without PyTorch."""

from __future__ import annotations

import pytest

from conftest import make_state

torch = pytest.importorskip("torch")

from morris_world_model.config import ModelConfig  # noqa: E402
from morris_world_model.critic import Critic  # noqa: E402
from morris_world_model.data import play_random_game  # noqa: E402
from morris_world_model.game import (  # noqa: E402
    Action,
    ActionKind,
    Player,
    initial_state,
    legal_actions,
)
from morris_world_model.model import JEPAWorldModel  # noqa: E402
from morris_world_model.model_player import ModelOpponent  # noqa: E402
from morris_world_model.referee import (  # noqa: E402
    TURNS_WITHOUT_MILL,
    Referee,
)
from morris_world_model.torch_networks import TorchNetworks  # noqa: E402

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)


def _networks(critic: Critic | None = None) -> TorchNetworks:
    """Untrained small networks; the same weights for the same seed."""
    return TorchNetworks(JEPAWorldModel(SMALL), critic or Critic(8, 8))


def _player() -> ModelOpponent:
    torch.manual_seed(0)
    return ModelOpponent(_networks(), seed=0)


def test_plays_a_legal_move() -> None:
    state = initial_state()
    assert _player().choose(state) in legal_actions(state)


def test_finds_a_win_that_the_referee_confirms() -> None:
    # White closes the mill 0-1-2 with 14 -> 2, then takes one of
    # Black's three stones: Black is left with two and loses. Even an
    # untrained critic must find this, because the referee ends the
    # game inside the lookahead.
    state = make_state(white=[0, 1, 14, 21], black=[10, 12, 19])
    assert _player().choose(state) == Action(ActionKind.MOVE, 2, 14)


class _FixedCritic(Critic):
    """Judges every position alike: White scores ``chance``."""

    def __init__(self, chance: float):
        super().__init__(SMALL.latent_dim, 8)
        self.chance = chance

    def white_score(self, latents: torch.Tensor) -> torch.Tensor:
        return torch.full((len(latents),), self.chance)


def _judging_alike(chance: float, seed: int) -> ModelOpponent:
    """Looks one turn ahead; only the referee tells moves apart."""
    torch.manual_seed(0)
    return ModelOpponent(
        _networks(_FixedCritic(chance)), lookahead_turns=1, seed=seed
    )


# White's stone shuffles 0 <-> 9, Black's 22 <-> 23. The game starts
# with White's stone on 9 and Black to move.
SHUFFLE_START = make_state(
    white=[9, 1, 4, 13], black=[21, 22, 15, 17], to_move=Player.BLACK
)
FORTH = Action(ActionKind.MOVE, 9, 0)


def _shuffled_twice() -> Referee:
    """White to move; 0 -> 9 brings the start position a third time."""
    referee = Referee(SHUFFLE_START)
    for origin, target in [
        (22, 23),
        (9, 0),
        (23, 22),
        (0, 9),
        (22, 23),
        (9, 0),
        (23, 22),
    ]:
        referee.play(Action(ActionKind.MOVE, target, origin))
    return referee


def test_avoids_a_repetition_when_ahead() -> None:
    for seed in range(5):
        referee = _shuffled_twice()
        seen = referee.seen.copy()
        move = _judging_alike(0.9, seed).choose(referee.state, referee)
        assert move != FORTH
        assert referee.seen == seen  # the search used a copy


def test_seeks_a_repetition_when_behind() -> None:
    for seed in range(5):
        referee = _shuffled_twice()
        move = _judging_alike(0.1, seed).choose(referee.state, referee)
        assert move == FORTH


def test_closes_a_mill_before_fifty_moves_run_out() -> None:
    # 14 -> 2 closes the mill 0-1-2; every other move is the 100th
    # turn without a mill, which the referee calls a draw.
    for seed in range(5):
        referee = Referee(
            make_state(white=[0, 1, 14, 21], black=[10, 12, 19, 22])
        )
        referee.turns_without_mill = TURNS_WITHOUT_MILL - 1
        move = _judging_alike(0.9, seed).choose(referee.state, referee)
        assert move == Action(ActionKind.MOVE, 2, 14)


def _minimax(player, referee, latent, turns_left, me, ply) -> float:
    """Plain minimax over the same children: the reference."""
    maximizing = referee.state.to_move is me
    values = []
    for child in player._children(referee, latent, turns_left, me, ply):
        value = child.value
        if child.turns_left:
            referee.play(child.action)
            value = _minimax(
                player, referee, child.latent, child.turns_left, me, ply + 1
            )
            referee.undo()
        values.append(value)
    return max(values) if maximizing else min(values)


@pytest.mark.parametrize("lookahead", [1, 2, 3])
def test_alpha_beta_finds_the_minimax_best_move(lookahead: int) -> None:
    import numpy as np

    rng = np.random.default_rng(lookahead)
    for plies in (12, 30):
        steps = play_random_game(rng, max_plies=plies)
        state = steps[-1][2]
        torch.manual_seed(plies)
        player = ModelOpponent(_networks(), lookahead, seed=0)
        me = state.to_move
        values = {}
        with torch.no_grad():
            referee = Referee(state)
            root = player.root_latent(state)
            for child in player._children(referee, root, lookahead, me, 0):
                value = child.value
                if child.turns_left:
                    referee.play(child.action)
                    value = _minimax(
                        player, referee, child.latent, child.turns_left, me, 1
                    )
                    referee.undo()
                values[child.action] = value
        chosen = player.choose(state)
        assert values[chosen] == pytest.approx(max(values.values()))


def test_prefers_the_nearer_win() -> None:
    # 14 -> 2 closes the mill 0-1-2 and wins at once (Black is left
    # with two stones). Looking three turns ahead, slower wins may
    # exist too; the immediate one must be chosen.
    state = make_state(white=[0, 1, 14, 21], black=[10, 12, 19])
    for seed in range(3):
        player = _judging_alike(0.5, seed)
        player.lookahead_turns = 3
        assert player.choose(state) == Action(ActionKind.MOVE, 2, 14)


def test_the_oracle_judges_real_positions() -> None:
    from morris_world_model.diagnostics import OracleLatentPlayer

    torch.manual_seed(0)
    oracle = OracleLatentPlayer(_networks(), seed=0)
    state = initial_state()
    assert oracle.choose(state) in legal_actions(state)


def test_quiescence_sees_a_mill_beyond_the_lookahead() -> None:
    # White has three stones; Black threatens 14 -> 23, closing the mill
    # 21-22-23 and taking White's third-last stone. Looking one turn
    # ahead, only quiescence sees it; White must block 23.
    state = make_state(white=[0, 4, 19], black=[21, 22, 14, 5])
    for seed in range(3):
        player = _judging_alike(0.5, seed)
        player.quiescence_turns = 1
        assert player.choose(state).target == 23
