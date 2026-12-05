from __future__ import annotations

from morris_world_model.game import Player
from morris_world_model.match import Score, play_game, run_match
from morris_world_model.opponents import RandomOpponent


def test_score_counts_from_one_side() -> None:
    score = Score()
    score.add(Player.WHITE, Player.WHITE)
    score.add(Player.BLACK, Player.WHITE)
    score.add(None, Player.WHITE)
    assert (score.wins, score.losses, score.draws) == (1, 1, 1)


def test_random_players_finish_games() -> None:
    result = play_game(RandomOpponent(seed=0), RandomOpponent(seed=1))
    assert result in (Player.WHITE, Player.BLACK, None)


def test_match_alternates_colours() -> None:
    result = run_match(RandomOpponent(seed=0), RandomOpponent(seed=1), 6)
    total = result.total
    assert total.wins + total.draws + total.losses == 6
    white = result.as_white
    black = result.as_black
    assert white.wins + white.draws + white.losses == 3
    assert black.wins + black.draws + black.losses == 3
