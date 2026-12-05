# Official draw rules, and why the model has to be told them

**Question (Sven):** isn't a draw by repetition an official rule
anyway? It is. The official rules, as summarised by
[Brettspielnetz](https://www.brettspielnetz.de/spielregeln/muehle.php),
know three draws: by agreement, the same position for the third time,
and 50 moves in a row without a mill (a move is one turn of each
side, so 100 turns).

## Before

* The referee knew the repetition rule (`89fda69`), but the model's
  search did not. Ahead against random moves, the model sometimes
  shuffled stones until the referee called a draw: 12 draws in 50
  games ([shipped model](2026-12-05-shipped-model.md)).
* Instead of the 50-move rule there was a cut-off after 300 actions,
  with no basis in the rules.

## What changed

1. `referee.py` (`3f15dc8`): the referee plays actions and remembers
   what the draw rules need, how often each position came up and the
   turns since the last mill. It can undo actions and be copied, so a
   player can search ahead with it.
2. Games end by the official rules only (`f12f607`): browser games and
   matches. The 300-action cut-off is gone. Training data can still be
   cut short with `max_plies`.
3. The model's search asks the referee (`c037ffc`): a line of play
   that ends in a draw is worth ½. Ahead (critic above ½), the model
   avoids draws; behind, it seeks them. The alpha-beta engine ignores
   the referee, so it stays the same yardstick as before.

Draw by agreement is left out: computer players do not offer draws,
and a person in the browser can start a new game.

## Why the model cannot learn these rules itself

The world model only ever sees the current position (76 numbers).
How often a position came up and how long ago the last mill was are
not in it; they are the history of the game. So these rules cannot be
learned from transitions, no matter how much data. They are referee
facts, like "the game is over", and the talk's claim holds: the model
gets no rules, the referee only tells it the verdicts.

## Measured

`experiments/pretrained_check.sh`, run `47522543328`: the same shipped
networks, nothing retrained, lookahead 2.

| Opponent           | Before (W/D/L) | Points | Now (W/D/L)  | Points |
|--------------------|----------------|-------:|--------------|-------:|
| Random moves, 50   | 38 / 12 / 0    | 88%    | 49 / 1 / 0   | 99%    |
| Alpha-beta depth 1 | 15 / 57 / 28   | 44%    | 31 / 42 / 27 | 52%    |
| Alpha-beta depth 2 | 1 / 35 / 64    | 18%    | 5 / 39 / 56  | 24%    |

Goal puzzles (horizon 3): 95 of 100, unchanged. Move time 0.03 s on
average, 0.34 s at most (before 0.11 s): the copied referee costs a
little, still fine for live play.

* **Against random moves the effect is clear:** 12 draws became 1.
* **Against the engine** both numbers went up, by about 1.5 to 1.7
  standard errors with 100 games each. Probably real, not proven.
  Plausible: behind, the model now steers into repetitions, and ahead
  it no longer gives wins away.

## Training data

Teacher games are played with the same referee. Of the 5,000 games of
the shipped critic, all were checked with the new rules: 3,470 wins,
1,529 draws by repetition, 1 by the 50-move rule, none reached the
200-action cut. Only that one game ends differently than before, so
the shipped networks still match the training scripts.

## Next steps

* Prefer nearer wins inside the lookahead, as the engine does.
* The choice of lookahead 2 was measured under the old rules. If
  lookahead 3 comes up again, measure it again under the new ones.
