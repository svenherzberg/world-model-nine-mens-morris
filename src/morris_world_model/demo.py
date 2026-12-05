"""Planning demo: let the trained model solve random puzzles."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .config import PlanConfig
from .device import resolve_device
from .model import load_checkpoint
from .planning import BeamSearchPlanner, Plan
from .puzzles import Puzzle, random_puzzle, solves
from .render import describe_actions, render_state, side_by_side

logger = logging.getLogger(__name__)


def run_planning_demo(checkpoint_path: Path, config: PlanConfig) -> float:
    """Solve ``config.num_puzzles`` puzzles and return the success rate."""
    device = resolve_device(config.device)
    model = load_checkpoint(checkpoint_path, device)
    planner = BeamSearchPlanner(model, config.beam_width, device)
    rng = np.random.default_rng(config.seed)

    solved = 0
    for index in range(config.num_puzzles):
        puzzle = random_puzzle(rng, config.horizon, config.max_opening_plies)
        plan = planner.plan(puzzle.start, puzzle.goal, config.horizon)
        success = solves(puzzle, plan.actions)
        solved += success
        if index < config.show:
            logger.info(_report(puzzle, plan, success, planner))

    rate = solved / config.num_puzzles
    logger.info(
        "solved %d / %d puzzles (%.0f%%) with horizon %d",
        solved,
        config.num_puzzles,
        100 * rate,
        config.horizon,
    )
    return rate


def _report(
    puzzle: Puzzle, plan: Plan, success: bool, planner: BeamSearchPlanner
) -> str:
    known = planner.imagined_distance(
        puzzle.start, puzzle.solution, puzzle.goal
    )
    boards = side_by_side(
        "START\n" + render_state(puzzle.start),
        "GOAL\n" + render_state(puzzle.goal),
    )
    lines = [
        "",
        boards,
        "",
        f"Known solution (imagined distance {known:.3f}):",
        *_indent(describe_actions(puzzle.start, puzzle.solution)),
        f"Plan (imagined distance {plan.distance:.3f}):",
        *_indent(describe_actions(puzzle.start, plan.actions)),
        "Result: " + ("reaches the goal" if success else "misses the goal"),
        "",
    ]
    return "\n".join(lines)


def _indent(lines: list[str]) -> list[str]:
    return [f"  {line}" for line in lines] or ["  (no moves)"]
