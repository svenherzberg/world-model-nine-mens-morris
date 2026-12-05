"""Smoke tests for the planner. Skipped if PyTorch is missing."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import ModelConfig  # noqa: E402
from morris_world_model.model import JEPAWorldModel  # noqa: E402
from morris_world_model.planning import BeamSearchPlanner  # noqa: E402
from morris_world_model.puzzles import execute, random_puzzle  # noqa: E402

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)


def test_plan_is_legal_and_within_horizon() -> None:
    model = JEPAWorldModel(SMALL)
    planner = BeamSearchPlanner(model, beam_width=8, device="cpu")
    puzzle = random_puzzle(
        np.random.default_rng(0), horizon=2, max_opening_plies=20
    )

    plan = planner.plan(puzzle.start, puzzle.goal, horizon=2)

    assert len(plan.actions) <= 2
    assert plan.distance >= 0
    execute(puzzle.start, plan.actions)  # raises on illegal moves


def test_imagined_distance_is_zero_for_a_perfect_model() -> None:
    model = JEPAWorldModel(SMALL)
    planner = BeamSearchPlanner(model, beam_width=8, device="cpu")
    start = random_puzzle(
        np.random.default_rng(1), horizon=1, max_opening_plies=10
    ).start
    # Without moves, start and goal coincide and the encoder equals its
    # EMA copy, so the imagined distance must be zero.
    assert planner.imagined_distance(start, [], start) == pytest.approx(0.0)


def test_encoded_distance_of_a_position_to_itself_is_zero() -> None:
    model = JEPAWorldModel(SMALL)
    planner = BeamSearchPlanner(model, beam_width=8, device="cpu")
    puzzle = random_puzzle(
        np.random.default_rng(2), horizon=1, max_opening_plies=10
    )
    assert planner.encoded_distance(puzzle.goal, puzzle.goal) == 0.0
    assert planner.encoded_distance(puzzle.start, puzzle.goal) > 0.0


def test_trace_lists_the_best_candidates_per_depth() -> None:
    model = JEPAWorldModel(SMALL)
    planner = BeamSearchPlanner(model, beam_width=8, device="cpu")
    puzzle = random_puzzle(
        np.random.default_rng(3), horizon=2, max_opening_plies=20
    )

    plan = planner.plan(puzzle.start, puzzle.goal, horizon=2, trace_size=3)

    assert len(plan.trace) == 2
    for depth, candidates in enumerate(plan.trace, start=1):
        assert 1 <= len(candidates) <= 3
        assert all(len(c.actions) == depth for c in candidates)
        distances = [c.distance for c in candidates]
        assert distances == sorted(distances)
    assert planner.plan(puzzle.start, puzzle.goal, horizon=2).trace == ()
