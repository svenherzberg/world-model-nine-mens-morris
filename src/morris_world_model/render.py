"""Text output of boards and moves."""

from __future__ import annotations

from collections.abc import Iterable

from .game import (
    EMPTY,
    Action,
    ActionKind,
    GameState,
    Player,
    apply_action,
)

# Every "o" is a point; reading order matches the point numbers 0..23.
_BOARD_TEMPLATE = "\n".join(
    [
        "o-----------o-----------o",
        "|           |           |",
        "|   o-------o-------o   |",
        "|   |       |       |   |",
        "|   |   o---o---o   |   |",
        "|   |   |       |   |   |",
        "o---o---o       o---o---o",
        "|   |   |       |   |   |",
        "|   |   o---o---o   |   |",
        "|   |       |       |   |",
        "|   o-------o-------o   |",
        "|           |           |",
        "o-----------o-----------o",
    ]
)

_SYMBOLS = {EMPTY: "+", Player.WHITE: "W", Player.BLACK: "B"}
_NAMES = {Player.WHITE: "White", Player.BLACK: "Black"}


def render_board(board: tuple[int, ...]) -> str:
    symbols = iter(_SYMBOLS[cell] for cell in board)
    return "".join(
        next(symbols) if char == "o" else char for char in _BOARD_TEMPLATE
    )


def render_state(state: GameState) -> str:
    """The board plus who is to move and the pieces still in hand."""
    status = (
        f"{_NAMES[state.to_move]} to move, in hand "
        f"W {state.hand(Player.WHITE)} B {state.hand(Player.BLACK)}"
    )
    if state.must_remove:
        status += ", must remove"
    return f"{render_board(state.board)}\n{status}"


def side_by_side(left: str, right: str, gap: int = 6) -> str:
    left_lines = left.splitlines()
    right_lines = right.splitlines()
    width = max(len(line) for line in left_lines) + gap
    height = max(len(left_lines), len(right_lines))
    left_lines += [""] * (height - len(left_lines))
    right_lines += [""] * (height - len(right_lines))
    return "\n".join(
        f"{a:<{width}}{b}".rstrip()
        for a, b in zip(left_lines, right_lines, strict=True)
    )


def describe_differences(expected: GameState, actual: GameState) -> str:
    """Everything that differs between two states, e.g. for a missed goal."""
    parts = [
        f"point {point} {_SYMBOLS[want]} vs {_SYMBOLS[got]}"
        for point, (want, got) in enumerate(
            zip(expected.board, actual.board, strict=True)
        )
        if want != got
    ]
    if expected.to_move != actual.to_move:
        parts.append(
            f"to move {_NAMES[expected.to_move]} vs {_NAMES[actual.to_move]}"
        )
    if expected.in_hand != actual.in_hand:
        parts.append(f"in hand {expected.in_hand} vs {actual.in_hand}")
    if expected.must_remove != actual.must_remove:
        parts.append(
            f"must remove {expected.must_remove} vs {actual.must_remove}"
        )
    return "; ".join(parts) or "none"


def describe_actions(start: GameState, actions: Iterable[Action]) -> list[str]:
    """Human-readable moves, e.g. ``White moves 4 -> 7``."""
    lines = []
    state = start
    for action in actions:
        lines.append(f"{_NAMES[state.to_move]} {_describe(action)}")
        state = apply_action(state, action)
    return lines


def _describe(action: Action) -> str:
    if action.kind is ActionKind.PLACE:
        return f"places on {action.target}"
    if action.kind is ActionKind.MOVE:
        return f"moves {action.origin} -> {action.target}"
    return f"removes the piece on {action.target}"
