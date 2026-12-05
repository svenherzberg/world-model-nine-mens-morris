"""Can an LLM solve the same planning puzzles?

The LLM gets the rules, the board numbering, the start and the goal
position as text, and has to answer with the move sequence that leads
from one to the other. Its answer is then checked with the rules
engine: could it be parsed, is every action legal, does it reach the
goal?

The LLM gets no tools and no way to try moves out: this measures
planning by generating text, the comparison the talk is about.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import LlmConfig
from .game import (
    MILLS,
    Action,
    ActionKind,
    GameState,
    Player,
    apply_action,
    legal_actions,
)
from .puzzles import Puzzle, random_puzzle
from .render import render_board

logger = logging.getLogger(__name__)

NUMBERED_BOARD = """\
0-----------1-----------2
|           |           |
|   3-------4-------5   |
|   |       |       |   |
|   |   6---7---8   |   |
|   |   |       |   |   |
9--10--11      12--13--14
|   |   |       |   |   |
|   |  15--16--17   |   |
|   |       |       |   |
|  18------19------20   |
|           |           |
21----------22----------23"""

RULES = """\
Rules of Nine Men's Morris:
- Two players, White and Black, take turns.
- Placing: while a player still has pieces in hand, their action is to
  place one piece on any empty point.
- Moving: once a player has no pieces in hand, their action is to move
  one of their pieces to an adjacent empty point. Two points are
  adjacent if they are next to each other on one of the lines below.
- Flying: a player with exactly 3 pieces on the board and none in hand
  may move a piece to any empty point.
- Mill: three pieces of one player on one line. A player who forms a
  mill by placing or moving a piece must then remove one opponent
  piece. The removal is a separate action by the same player. Pieces
  that are part of a mill may only be removed if all opponent pieces
  are part of mills.
- Lines: {lines}"""

PROMPT = """\
You are given two positions of Nine Men's Morris, a start and a goal.
Find the sequence of exactly {horizon} action(s) that leads from the
start position to the goal position. Every placement, move and removal
counts as one action, and each action must be made by the player whose
turn it is.

Points are numbered like this:

{numbering}

{rules}

START POSITION
{start}

GOAL POSITION
{goal}

You may think step by step. End your answer with one JSON object in
exactly this format (the example shows the three kinds of actions):
{{"actions": [{{"player": "white", "type": "place", "to": 4}},
{{"player": "black", "type": "move", "from": 3, "to": 10}},
{{"player": "white", "type": "remove", "at": 9}}]}}"""


class LlmClient(Protocol):
    def complete(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Check:
    """The verdict of the rules engine on one LLM answer."""

    parsed: bool
    legal: bool
    solved: bool
    error: str = ""


def build_prompt(puzzle: Puzzle) -> str:
    lines = ", ".join("-".join(str(p) for p in mill) for mill in MILLS)
    return PROMPT.format(
        horizon=len(puzzle.solution),
        numbering=NUMBERED_BOARD,
        rules=RULES.format(lines=lines),
        start=describe_position(puzzle.start),
        goal=describe_position(puzzle.goal),
    )


def describe_position(state: GameState) -> str:
    """A position as a picture plus the same facts as plain lists."""
    white = ", ".join(map(str, state.points_of(Player.WHITE))) or "none"
    black = ", ".join(map(str, state.points_of(Player.BLACK))) or "none"
    lines = [
        render_board(state.board),
        "(W = white, B = black, + = empty)",
        f"White pieces on: {white}",
        f"Black pieces on: {black}",
        f"Pieces in hand: white {state.hand(Player.WHITE)}, "
        f"black {state.hand(Player.BLACK)}",
        f"To move: {state.to_move.name.lower()}",
    ]
    if state.must_remove:
        lines.append(
            f"{state.to_move.name.lower()} has just formed a mill and "
            "must remove an opponent piece."
        )
    return "\n".join(lines)


def parse_answer(text: str) -> list[tuple[Player, Action]]:
    """The actions in the last JSON object of the form {"actions": [...]}.

    Raises ``ValueError`` if there is none or it is malformed.
    """
    data = _last_actions_object(text)
    try:
        return [_parse_action(item) for item in data["actions"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed action: {error}") from error


def check_answer(puzzle: Puzzle, text: str) -> Check:
    try:
        actions = parse_answer(text)
    except ValueError as error:
        return Check(parsed=False, legal=False, solved=False, error=str(error))

    state = puzzle.start
    for number, (player, action) in enumerate(actions, start=1):
        if player != state.to_move:
            return _illegal(f"action {number}: not their turn")
        if action not in legal_actions(state):
            return _illegal(f"action {number}: against the rules")
        state = apply_action(state, action)
    if state != puzzle.goal:
        return Check(
            parsed=True,
            legal=True,
            solved=False,
            error="legal, but does not reach the goal",
        )
    return Check(parsed=True, legal=True, solved=True)


def _illegal(reason: str) -> Check:
    return Check(parsed=True, legal=False, solved=False, error=reason)


def answer_json(start: GameState, actions: Sequence[Action]) -> str:
    """The answer format for a known action sequence (for tests, examples)."""
    items = []
    state = start
    for action in actions:
        item: dict[str, object] = {"player": state.to_move.name.lower()}
        if action.kind is ActionKind.PLACE:
            item.update(type="place", to=action.target)
        elif action.kind is ActionKind.MOVE:
            item.update(type="move", to=action.target)
            item["from"] = action.origin
        else:
            item.update(type="remove", at=action.target)
        items.append(item)
        state = apply_action(state, action)
    return json.dumps({"actions": items})


def run_llm_baseline(config: LlmConfig, client: LlmClient) -> None:
    """Ask the LLM to solve the planning demo's puzzles, horizon by horizon.

    Same seed and puzzle settings as ``plan``, so both solve exactly the
    same puzzles. Every answer is written to ``config.answers``.
    """
    config.answers.parent.mkdir(parents=True, exist_ok=True)
    with config.answers.open("w") as answers:
        for horizon in config.horizons:
            rng = np.random.default_rng(config.seed)
            checks = []
            costs = []
            for index in range(config.num_puzzles):
                puzzle = random_puzzle(rng, horizon, config.max_opening_plies)
                start = time.perf_counter()
                response = client.complete(build_prompt(puzzle))
                cost = {
                    "seconds": time.perf_counter() - start,
                    **getattr(client, "last_usage", {}),
                }
                costs.append(cost)
                check = check_answer(puzzle, response)
                checks.append(check)
                record = {"horizon": horizon, "puzzle": index, **asdict(check)}
                record.update(cost)
                record["response"] = response
                answers.write(json.dumps(record) + "\n")
                if index < config.show:
                    logger.info(
                        _report(horizon, index, puzzle, response, check)
                    )
            _log_summary(config.model, horizon, checks)
            _log_costs(costs)
    logger.info("saved all answers to %s", config.answers)


def _last_actions_object(text: str) -> dict:
    decoder = json.JSONDecoder()
    for position in range(len(text) - 1, -1, -1):
        if text[position] != "{":
            continue
        try:
            data, _ = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("actions"), list):
            return data
    raise ValueError('no JSON object with "actions" found')


def _parse_action(item: dict) -> tuple[Player, Action]:
    player = {"white": Player.WHITE, "black": Player.BLACK}[
        str(item["player"]).lower()
    ]
    kind = str(item["type"]).lower()
    if kind == "place":
        return player, Action(ActionKind.PLACE, int(item["to"]))
    if kind == "move":
        return player, Action(
            ActionKind.MOVE, int(item["to"]), int(item["from"])
        )
    if kind == "remove":
        return player, Action(ActionKind.REMOVE, int(item["at"]))
    raise ValueError(f"unknown action type: {kind}")


def _log_summary(model: str, horizon: int, checks: list[Check]) -> None:
    total = len(checks)
    parsed = sum(c.parsed for c in checks)
    legal = sum(c.legal for c in checks)
    solved = sum(c.solved for c in checks)
    logger.info(
        "%s, horizon %d: solved %d / %d (%.0f%%) | answer parsed %d, "
        "all actions legal %d",
        model,
        horizon,
        solved,
        total,
        100 * solved / total,
        parsed,
        legal,
    )


def _log_costs(costs: list[dict]) -> None:
    """Time per answer and, where the client reports them, tokens."""
    seconds = [cost["seconds"] for cost in costs]
    message = (
        f"{np.mean(seconds):.1f} s per answer on average, "
        f"{max(seconds):.1f} s at most"
    )
    if all("output_tokens" in cost for cost in costs):
        inputs = [cost["input_tokens"] for cost in costs]
        outputs = [cost["output_tokens"] for cost in costs]
        message += (
            f"; tokens per answer: {np.mean(inputs):.0f} in, "
            f"{np.mean(outputs):.0f} out on average, "
            f"{max(outputs)} out at most"
        )
    logger.info(message)


def _report(
    horizon: int, index: int, puzzle: Puzzle, response: str, check: Check
) -> str:
    verdict = "solved" if check.solved else f"not solved ({check.error})"
    return "\n".join(
        [
            "",
            f"HORIZON {horizon}, PUZZLE {index}: {verdict}",
            f"Known solution: {answer_json(puzzle.start, puzzle.solution)}",
            "LLM answer:",
            response.strip(),
            "",
        ]
    )


def write_example_prompt(path: Path, puzzle: Puzzle) -> None:
    """Save one prompt, so readers can see exactly what the LLM gets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_prompt(puzzle) + "\n")
