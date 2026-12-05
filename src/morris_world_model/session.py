"""One game between a human and a computer opponent.

This is the game logic behind the browser UI, kept free of any web
code so it can be tested directly. Actions travel as small JSON
objects: ``{"kind": "move", "origin": 4, "target": 7}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .game import (
    MILLS,
    Action,
    ActionKind,
    GameState,
    Player,
    legal_actions,
    winner,
)
from .opponents import Opponent
from .referee import DrawReason, Referee


@dataclass
class GameSession:
    opponent: Opponent
    human: Player
    # The position, and what it takes to call draws.
    referee: Referee = field(default_factory=Referee)
    # The opponent's actions of its last turn, for highlighting.
    last_actions: list[Action] = field(default_factory=list)
    # Every action of the game with the player who made it.
    history: list[tuple[Player, Action]] = field(default_factory=list)

    @classmethod
    def start(cls, opponent: Opponent, human: Player) -> GameSession:
        session = cls(opponent=opponent, human=human)
        session._let_opponent_play()
        return session

    @property
    def state(self) -> GameState:
        return self.referee.state

    @property
    def plies(self) -> int:
        return len(self.history)

    def is_over(self) -> bool:
        return self.referee.is_over()

    def draw_reason(self) -> DrawReason | None:
        return self.referee.draw_reason()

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
        reason = self.draw_reason()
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
            "winner": None if result is None else _name(result),
            "draw": reason is not None,
            "drawReason": None if reason is None else reason.value,
        }

    def _let_opponent_play(self) -> None:
        """The opponent acts until it is the human's turn (or game over).

        That can be two actions: a move that closes a mill, then the
        removal of a piece.
        """
        while not self.is_over() and self.state.to_move is not self.human:
            action = self.opponent.choose(self.state, self.referee)
            self._apply(action)
            self.last_actions.append(action)

    def _apply(self, action: Action) -> None:
        self.history.append((self.state.to_move, action))
        self.referee.play(action)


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
