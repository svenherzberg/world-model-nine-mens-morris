# Looking three turns ahead: helps against the weak engine, not the strong one

**Context:** does the model play better if it imagines three turns
instead of two (own move, reply, own move)? Only move time at play
time matters for the talk; training may take as long as it needs.
Before measuring we fixed the rule: **3 is worth it if it scores at
least 10 points more than 2 against the engine at depth 2, at under
2 s per move on average.**

Also new for this measurement: a position repeated for the third time
is a draw (`89fda69`); matches report points, game lengths and move
times (`38c96e3`); teacher games are clean, random only in the
opening (`e3b05c4`).

**Experiment:** timing test `experiments/lookahead_timing.sh`
(run `47512067161`), then `experiments/lookahead_ladder.sh`
(run `47512495150`, commit `893f3b8`). World model from 1,000 random
games; critic from those plus 5,000 clean teacher games ("mix"). 100
games per cell, colours alternating.

## Observation

Teacher games: 5,000 games in about 22 minutes, 3,470 decided, the
rest drawn by repetition; about 55 actions per game.

Points (win 1, draw ½) and move time of the model:

| Lookahead | vs depth 1 | vs depth 2 | Time per move: average / maximum |
|----------:|-----------:|-----------:|---------------------------------:|
| 1 turn    | 0%         | 2%         | 0.001 s / 0.002 s                |
| 2 turns   | 46%        | 22%        | 0.011 s / 0.13 s                 |
| 3 turns   | **70%**    | 19%        | 0.22 s / **6.4 s**               |

In detail, lookahead 3 against depth 1: 48 wins, 43 draws, 9 losses.
Against depth 2: 1 win, 36 draws, 63 losses.

Critic from teacher games only, lookahead 2: 32% against depth 1, 22%
against depth 2, so no better than the mix.

## Interpretation

* **By the rule: no.** Against depth 2, three turns score 19% instead
  of 22%, within the noise of 100 games. The model stays at two.
* **But three turns clearly help against the weaker engine:** from 46%
  to 70%, the first time the model beats an engine more often than it
  loses. It sees its own follow-up, e.g. that it can close a mill next
  turn.
* **Why not against depth 2?** With three turns the search ends after
  the model's own move and never sees the reply to it: it is
  optimistic. A weak opponent does not punish that, a stronger one
  does. Four turns would close that gap, at roughly twenty times the
  cost.
* **The worst case is too slow for the stage.** 0.22 s on average is
  fine, but single moves took 6.4 s, most likely with three stones
  left, when every stone may jump anywhere. Without pruning in the
  model's search, that is not live-ready.
* **One turn alone is useless:** without imagining the reply, the
  model loses every game.
* **Clean teacher games did not measurably help.** At lookahead 2 the
  mix critic scores 46% and 22%, the earlier critic with 20 % random
  teacher moves 43% and 22% (50 games). The critic's training signal,
  one outcome per game, seems to be the limit, not the teacher.

## Consequence

* Lookahead stays at 2 turns, the shipped model uses the mix critic.
* If a stronger live opponent is wanted later: alpha-beta pruning in
  the model's search, then measure 3 and 4 turns again. Pruning does
  not change what the model plays, only how fast.

## For the talk

"Looking further ahead helps, until the opponent punishes optimism."
And: the model needs to imagine the opponent's reply. One turn of
lookahead, without it, loses every game.
