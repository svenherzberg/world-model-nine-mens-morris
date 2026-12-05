from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morris_world_model.config import LlmConfig
from morris_world_model.game import Action, ActionKind, Player
from morris_world_model.llm_baseline import (
    answer_json,
    build_prompt,
    check_answer,
    parse_answer,
    run_llm_baseline,
)
from morris_world_model.puzzles import Puzzle, random_puzzle


def _puzzle(horizon: int = 2, seed: int = 0) -> Puzzle:
    return random_puzzle(np.random.default_rng(seed), horizon, 60)


def test_prompt_contains_both_positions_and_the_horizon() -> None:
    puzzle = _puzzle(horizon=3)
    prompt = build_prompt(puzzle)
    assert "exactly 3 action(s)" in prompt
    assert "START POSITION" in prompt and "GOAL POSITION" in prompt
    assert "0-1-2" in prompt  # the lines are listed


def test_parse_answer_takes_the_last_json_object() -> None:
    text = (
        'First idea: {"actions": []}\n'
        "Final answer:\n```json\n"
        '{"actions": [{"player": "White", "type": "move", '
        '"from": 4, "to": 7}, {"player": "black", "type": "remove", '
        '"at": 9}]}\n```'
    )
    assert parse_answer(text) == [
        (Player.WHITE, Action(ActionKind.MOVE, 7, 4)),
        (Player.BLACK, Action(ActionKind.REMOVE, 9)),
    ]


def test_known_solution_is_solved() -> None:
    puzzle = _puzzle()
    check = check_answer(puzzle, answer_json(puzzle.start, puzzle.solution))
    assert check.parsed and check.legal and check.solved


def test_unparseable_answer() -> None:
    check = check_answer(_puzzle(), "I am not sure.")
    assert not check.parsed and not check.solved


def test_wrong_player_is_illegal() -> None:
    puzzle = _puzzle()
    data = json.loads(answer_json(puzzle.start, puzzle.solution))
    data["actions"][0]["player"] = (
        "black" if data["actions"][0]["player"] == "white" else "white"
    )
    check = check_answer(puzzle, json.dumps(data))
    assert check.parsed and not check.legal
    assert "not their turn" in check.error


def test_legal_but_wrong_sequence() -> None:
    puzzle = _puzzle(horizon=2)
    check = check_answer(
        puzzle, answer_json(puzzle.start, puzzle.solution[:1])
    )
    assert check.legal and not check.solved


class _CluelessClient:
    """Stands in for an LLM in tests; never gives a usable answer."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "no idea"


def test_run_writes_one_answer_per_puzzle(tmp_path: Path) -> None:
    answers = tmp_path / "answers.jsonl"
    config = LlmConfig(horizons=(1, 2), num_puzzles=3, show=1, answers=answers)
    client = _CluelessClient()
    run_llm_baseline(config, client)
    records = [json.loads(line) for line in answers.read_text().splitlines()]
    assert len(records) == len(client.prompts) == 6
    assert [r["horizon"] for r in records] == [1, 1, 1, 2, 2, 2]
    assert not any(r["solved"] for r in records)
