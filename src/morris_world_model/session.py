"""One game between a human and a computer opponent.

This is the game logic behind the browser UI, kept free of any web
code so it can be tested directly. Actions travel as small JSON
objects: ``{"kind": "move", "origin": 4, "target": 7}``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .game import (
    MILLS,
    Action,
    ActionKind,
    GameState,
    Player,
    apply_action,
    initial_state,
    legal_actions,
    winner,
)
from .opponents import Opponent
from .referee import DRAW_REPETITIONS

MAX_PLIES = 300  # after this many actions the game counts as a draw


@dataclass
class GameSession:
    opponent: Opponent
    human: Player
    state: GameState = field(default_factory=initial_state)
    plies: int = 0
    # The opponent's actions of its last turn, for highlighting.
    last_actions: list[Action] = field(default_factory=list)
    # Every action of the game with the player who made it.
    history: list[tuple[Player, Action]] = field(default_factory=list)
    # How often each position has come up, for draws by repetition.
    seen: Counter[GameState] = field(default_factory=Counter)

    @classmethod
    def start(cls, opponent: Opponent, human: Player) -> GameSession:
        session = cls(opponent=opponent, human=human)
        session.seen[session.state] += 1
        session._let_opponent_play()
        return session

    def is_over(self) -> bool:
        return winner(self.state) is not None or self.draw_reason() is not None

    def draw_reason(self) -> str | None:
        """``repetition`` or ``limit`` if the game ended in a draw."""
        if winner(self.state) is not None:
            return None
        if self.seen[self.state] >= DRAW_REPETITIONS:
            return "repetition"
        if self.plies >= MAX_PLIES:
            return "limit"
        return None

    def play(self, action: Action) -> None:
        """Apply the human's action, then let the opponent answer."""
        if self.is_over():
            raise ValueError("the game is over")
        if self.state.to_move is not self.human:
            raise ValueError("it is not your turn")
        if action not in legal_actions(self.state):
            raise ValueError("this action is not allowed")
        self._apply(action)
        self.last_actions = []
        self._let_opponent_play()

    def snapshot(self) -> dict:
        """Everything the browser needs to draw the game."""
        state = self.state
        result = winner(state)
        human_to_move = state.to_move is self.human and not self.is_over()
        return {
            "board": list(state.board),
            "toMove": _name(state.to_move),
            "inHand": {
                "white": state.hand(Player.WHITE),
                "black": state.hand(Player.BLACK),
            },
            "mustRemove": state.must_remove,
            "human": _name(self.human),
            "opponent": self.opponent.name,
            "legal": (
                [action_to_json(a) for a in legal_actions(state)]
                if human_to_move
                else []
            ),
            "lastActions": [action_to_json(a) for a in self.last_actions],
            "history": [
                {"player": _name(player), **action_to_json(action)}
                for player, action in self.history
            ],
            "mills": _mills(state),
            "plies": self.plies,
            "maxPlies": MAX_PLIES,
            "winner": None if result is None else _name(result),
            "draw": self.draw_reason() is not None,
            "drawReason": self.draw_reason(),
        }

    def _let_opponent_play(self) -> None:
        """The opponent acts until it is the human's turn (or game over).

        That can be two actions: a move that closes a mill, then the
        removal of a piece.
        """
        while not self.is_over() and self.state.to_move is not self.human:
            action = self.opponent.choose(self.state)
            self._apply(action)
            self.last_actions.append(action)

    def _apply(self, action: Action) -> None:
        self.history.append((self.state.to_move, action))
        self.state = apply_action(self.state, action)
        self.seen[self.state] += 1
        self.plies += 1


def action_to_json(action: Action) -> dict:
    return {
        "kind": action.kind.name.lower(),
        "origin": action.origin,
        "target": action.target,
    }


def action_from_json(data: dict) -> Action:
    try:
        kind = ActionKind[str(data["kind"]).upper()]
        origin = data.get("origin")
        return Action(
            kind,
            int(data["target"]),
            None if origin is None else int(origin),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"malformed action: {data}") from error


def _name(player: Player) -> str:
    return player.name.lower()


def _mills(state: GameState) -> list[dict]:
    """Mills currently on the board, for highlighting."""
    found = []
    for mill in MILLS:
        cells = {state.board[point] for point in mill}
        if len(cells) == 1 and (cell := cells.pop()) != 0:
            found.append({"points": list(mill), "player": _name(Player(cell))})
    return found
