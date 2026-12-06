"""Tests for the macro model and the hierarchical planner."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from morris_world_model.config import MacroConfig, ModelConfig  # noqa: E402
from morris_world_model.data import generate_transitions  # noqa: E402
from morris_world_model.hierarchical_planning import (  # noqa: E402
    HierarchicalPlanner,
)
from morris_world_model.hierarchy import (  # noqa: E402
    MacroModel,
    load_macro,
    save_macro,
    train_macro,
)
from morris_world_model.model import JEPAWorldModel  # noqa: E402
from morris_world_model.planning import BeamSearchPlanner  # noqa: E402
from morris_world_model.puzzles import execute, random_puzzle  # noqa: E402

SMALL = ModelConfig(latent_dim=8, hidden_dim=16, action_dim=4)
TINY_MACRO = MacroConfig(
    steps=2,
    macro_dim=4,
    action_dim=4,
    hidden_dim=16,
    jumps=2,
    epochs=1,
    batch_size=32,
)


def test_macro_rollout_returns_one_latent_per_jump() -> None:
    macro = MacroModel(8, TINY_MACRO)
    latents = torch.zeros(3, 8)
    actions = torch.randint(0, 100, (3, 6))

    jumped = macro.rollout(latents, actions)

    assert jumped.shape == (3, 3, 8)
    first = macro.jump(latents, actions[:, :2])
    assert torch.allclose(jumped[:, 0], first)


def test_train_macro_learns_a_prior_and_round_trips(tmp_path) -> None:
    world_model = JEPAWorldModel(SMALL)
    games = generate_transitions(num_games=12, max_plies=60)

    macro = train_macro(world_model, games, TINY_MACRO, torch.device("cpu"))

    assert torch.all(macro.macro_std > 0)
    assert not torch.allclose(macro.macro_mean, torch.zeros(4))
    path = tmp_path / "macro.pt"
    save_macro(macro, path)
    loaded = load_macro(path)
    assert torch.equal(loaded.macro_mean, macro.macro_mean)
    assert loaded.config == macro.config


def test_targets_equal_to_the_goal_change_nothing() -> None:
    model = JEPAWorldModel(SMALL)
    planner = BeamSearchPlanner(model, beam_width=8, device="cpu")
    puzzle = random_puzzle(
        np.random.default_rng(5), horizon=3, max_opening_plies=20
    )
    goal = planner.model.encode_target(planner._features(puzzle.goal))[0]

    plain = planner.plan(puzzle.start, puzzle.goal, horizon=3)
    targeted = planner.plan(
        puzzle.start, puzzle.goal, horizon=3, targets=[goal] * 3
    )

    assert targeted.actions == plain.actions
    assert targeted.distance == pytest.approx(plain.distance)


@pytest.mark.parametrize(
    ("subgoals", "reanchor"), [(True, False), (False, True), (True, True)]
)
def test_hierarchical_plans_are_legal(subgoals: bool, reanchor: bool) -> None:
    model = JEPAWorldModel(SMALL)
    macro = MacroModel(8, TINY_MACRO)
    planner = HierarchicalPlanner(
        model,
        macro,
        beam_width=8,
        device="cpu",
        merge_radius=0.01,
        subgoals=subgoals,
        reanchor=reanchor,
        samples=32,
        elites=4,
        iterations=2,
    )
    puzzle = random_puzzle(
        np.random.default_rng(6), horizon=4, max_opening_plies=20
    )

    plan = planner.plan(puzzle.start, puzzle.goal, horizon=4)

    assert len(plan.actions) <= 4
    execute(puzzle.start, plan.actions)  # raises on illegal moves
    known = planner.imagined_distance(
        puzzle.start, puzzle.solution, puzzle.goal
    )
    assert np.isfinite(known)
    if subgoals:
        targets = planner.subgoal_targets(puzzle.start, puzzle.goal, 4)
        assert len(targets) == 4
        assert torch.equal(targets[0], targets[1])
