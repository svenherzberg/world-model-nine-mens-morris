"""Planning demo: let the trained model solve random puzzles."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch

from .config import PlanConfig
from .device import resolve_device
from .model import JEPAWorldModel, load_checkpoint
from .planning import BeamSearchPlanner, Candidate, Plan
from .puzzles import Puzzle, execute, random_puzzle, solves
from .render import (
    describe_actions,
    describe_differences,
    render_state,
    side_by_side,
)

logger = logging.getLogger(__name__)


def run_planning_demo(checkpoint_path: Path, config: PlanConfig) -> float:
    """Solve ``config.num_puzzles`` puzzles and return the success rate."""
    device = resolve_device(config.device)
    model = load_checkpoint(checkpoint_path, device)
    planner = _planner(model, config, device)
    rng = np.random.default_rng(config.seed)

    solved = 0
    model_errors = 0
    seconds = []
    plans = []
    for index in range(config.num_puzzles):
        puzzle = random_puzzle(rng, config.horizon, config.max_opening_plies)
        start = time.perf_counter()
        plan = planner.plan(
            puzzle.start, puzzle.goal, config.horizon, config.trace
        )
        seconds.append(time.perf_counter() - start)
        plans.append(plan)
        success = solves(puzzle, plan.actions)
        solved += success
        if not success and _is_model_error(puzzle, plan, planner):
            model_errors += 1
        if index < config.show or (config.show_failures and not success):
            logger.info(_report(index, puzzle, plan, success, planner))

    rate = solved / config.num_puzzles
    failures = config.num_puzzles - solved
    logger.info(
        "solved %d / %d puzzles (%.0f%%) with horizon %d",
        solved,
        config.num_puzzles,
        100 * rate,
        config.horizon,
    )
    logger.info(
        "failures: %d model errors, %d search errors",
        model_errors,
        failures - model_errors,
    )
    logger.info(
        "planning took %.1f ms per puzzle on average, %.1f ms at most",
        1000 * float(np.mean(seconds)),
        1000 * max(seconds),
    )
    _log_search_statistics(plans, config)
    return rate


def _planner(
    model: JEPAWorldModel, config: PlanConfig, device: torch.device
) -> BeamSearchPlanner:
    """The flat beam search, or the hierarchical one with a macro model."""
    if config.macro is None:
        return BeamSearchPlanner(
            model, config.beam_width, device, config.merge_radius
        )
    from .hierarchical_planning import HierarchicalPlanner
    from .hierarchy import load_macro

    logger.info(
        "hierarchical planning (%s), %s", config.hierarchy, config.macro
    )
    return HierarchicalPlanner(
        model,
        load_macro(config.macro, device),
        config.beam_width,
        device,
        config.merge_radius,
        subgoals=config.hierarchy in ("subgoals", "both"),
        reanchor=config.hierarchy in ("reanchor", "both"),
    )


def _log_search_statistics(plans: list[Plan], config: PlanConfig) -> None:
    """How much of the beam held positions it already had.

    Duplicates are counted on the real board, for this report only:
    the planner itself never compares real positions.
    """
    slots = sum(plan.beam_slots for plan in plans)
    duplicates = sum(plan.duplicate_slots for plan in plans)
    logger.info(
        "beam width %d, merge radius %g, %s: %.1f%% of beam slots held a "
        "position already in the beam; %.0f candidates merged per puzzle",
        config.beam_width,
        config.merge_radius,
        "flat" if config.macro is None else config.hierarchy,
        100 * duplicates / max(slots, 1),
        sum(plan.merged for plan in plans) / max(len(plans), 1),
    )


def _is_model_error(
    puzzle: Puzzle, plan: Plan, planner: BeamSearchPlanner
) -> bool:
    """Whether a failed plan is the model's fault rather than the search's.

    If the model imagines the wrong plan at least as close to the goal
    as the known solution, a better search would not have helped: the
    model itself prefers the wrong answer. Otherwise the beam search
    dropped the better sequence on the way (a search error).
    """
    known = planner.imagined_distance(
        puzzle.start, puzzle.solution, puzzle.goal
    )
    return plan.distance <= known


def _report(
    index: int,
    puzzle: Puzzle,
    plan: Plan,
    success: bool,
    planner: BeamSearchPlanner,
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
        f"PUZZLE {index}",
        boards,
        "",
        f"Known solution (imagined distance {known:.3f}):",
        *_indent(describe_actions(puzzle.start, puzzle.solution)),
        f"Plan (imagined distance {plan.distance:.3f}):",
        *_indent(describe_actions(puzzle.start, plan.actions)),
        *_trace_lines(puzzle, plan),
    ]
    if success:
        lines.append("Result: reaches the goal")
    else:
        lines.extend(_miss_details(puzzle, plan, planner))
    lines.append("")
    return "\n".join(lines)


def _miss_details(
    puzzle: Puzzle, plan: Plan, planner: BeamSearchPlanner
) -> list[str]:
    """Where the plan really ends, and how far that is from the goal.

    ``encoded distance`` compares the real end position with the goal,
    both through the target encoder. Close to zero means the encoder
    cannot tell the two positions apart. Large, while the imagined
    distance is small, means the predictor imagined the plan wrongly.
    """
    reached = execute(puzzle.start, plan.actions)
    encoded = planner.encoded_distance(reached, puzzle.goal)
    return [
        "Result: misses the goal",
        side_by_side(
            "GOAL\n" + render_state(puzzle.goal),
            "PLAN ENDS IN\n" + render_state(reached),
        ),
        f"Differences: {describe_differences(puzzle.goal, reached)}",
        f"Encoded distance of the real end position: {encoded:.3f}",
    ]


def _trace_lines(puzzle: Puzzle, plan: Plan) -> list[str]:
    """How the search ranked the imagined sequences, depth by depth."""
    if not plan.trace:
        return []
    lines = ["Search (best candidates per depth, imagined distance):"]
    for depth, candidates in enumerate(plan.trace, start=1):
        lines.append(f"  depth {depth}")
        for candidate in candidates:
            moves = ", ".join(
                describe_actions(puzzle.start, candidate.actions)
            )
            note = _candidate_note(puzzle, candidate)
            lines.append(f"    {candidate.distance:.3f}  {moves}{note}")
    return lines


def _candidate_note(puzzle: Puzzle, candidate: Candidate) -> str:
    depth = len(candidate.actions)
    if execute(puzzle.start, candidate.actions) == puzzle.goal:
        return "  <- reaches the goal"
    if candidate.actions == puzzle.solution[:depth]:
        return "  <- start of the known solution"
    return ""


def _indent(lines: list[str]) -> list[str]:
    return [f"  {line}" for line in lines] or ["  (no moves)"]
