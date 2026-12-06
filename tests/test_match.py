from __future__ import annotations

from functools import partial

from morris_world_model.game import Player
from morris_world_model.match import Score, play_game, run_match
from morris_world_model.opponents import RandomOpponent
from morris_world_model.players import random_player

PLAYER = partial(random_player, 0)
OPPONENT = partial(random_player, 1)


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
    result = run_match(PLAYER, OPPONENT, 6)
    total = result.total
    assert total.wins + total.draws + total.losses == 6
    white = result.as_white
    black = result.as_black
    assert white.wins + white.draws + white.losses == 3
    assert black.wins + black.draws + black.losses == 3


def test_match_records_lengths_and_move_times() -> None:
    result = run_match(PLAYER, OPPONENT, 4)
    assert len(result.game_lengths) == 4
    assert all(length > 0 for length in result.game_lengths)
    # Turns alternate, and a turn has one or two actions (a removal
    # after a mill), so the player makes at least a quarter of them.
    actions = sum(result.game_lengths)
    assert actions // 4 - 4 <= len(result.move_seconds) <= actions
    assert all(seconds >= 0 for seconds in result.move_seconds)


def test_points_count_draws_as_half() -> None:
    score = Score(wins=1, draws=2, losses=1)
    assert score.points == 0.5


def test_parallel_matches_play_the_same_games() -> None:
    alone = run_match(PLAYER, OPPONENT, 6, processes=1)
    together = run_match(PLAYER, OPPONENT, 6, processes=2)
    assert together.game_lengths == alone.game_lengths
    assert together.total == alone.total


def test_matches_count_distinct_games() -> None:
    from morris_world_model.players import alphabeta_player

    engine = partial(alphabeta_player, 1, 0)
    same = run_match(engine, engine, 4)
    varied = run_match(engine, engine, 4, opening_moves=2)
    assert 1 <= same.distinct_games <= 4
    assert varied.distinct_games == 4  # four different openings
    again = run_match(engine, engine, 4, opening_moves=2)
    assert again.game_keys == varied.game_keys  # game n: same opening
