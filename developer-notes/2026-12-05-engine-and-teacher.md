# An engine as teacher and benchmark: design

**Context:** step 3 of the plan in the
[world-model-as-player note](2026-12-05-world-model-as-player.md).
Against random moves the model won 100 of 100 games, so random moves
can no longer tell a better model from a worse one, and random games
teach the critic little more than counting stones.

## The engine (`engine.py`, `cc53829`)

A classic alpha-beta search, about 150 lines on top of our rules:

* **Search:** minimax with alpha-beta pruning over single actions.
  After a mill the same player acts again, so the side to move is read
  from the position, not from the depth. A pending removal is always
  searched to the end, even at depth 0, so a capture is never cut off
  half-way. Removals are tried first, which prunes better.
* **Evaluation**, hand-written, White minus Black:
  material 10 per stone (board and hand), closed mills 2, open
  two-in-a-rows 2, free neighbouring points 0.5. Wins score 1,000 plus
  the remaining depth, so faster wins are preferred.
* **Speed** on one core: under 10 ms per move at depth 2, about 70 ms
  at depth 3.
* **Variety:** `epsilon` is the share of random moves; equally good
  moves are picked at random.

The weights are our own simple choice, not tuned. The engine only has
to be clearly better than random and get stronger with depth.

## Two roles, never the player

* **Benchmark:** a ladder of opponents, random moves and the engine at
  depth 1, 2 and 3 (`match --opponent alphabeta --depth N`, `ce7264c`).
* **Teacher:** the engine plays itself (`teacher`, `cb6bbdf`), depth 2
  with 20 % random moves. 100 games took about 30 s on two cores; all
  were decided, about 70 actions each. Random games, in comparison, end
  undecided in about a third of cases and last about 150 actions.

The world model and the critic only watch these games. The engine
never chooses a move for them, so "no rules" still holds for what the
model does at play time. Honest caveat for the talk: through the
teacher games, the knowledge in the hand-written evaluation flows
indirectly into the critic.

## One data format for all games (`8105825`)

Every transition now stores how its game ended. The critic trains on
any recorded games instead of generating its own, and `train` as well
as `train-critic` take several files, e.g.
`--data data/transitions.npz data/teacher.npz`.

Side effect: the default critic now learns from the 1,000 random games
the world model was trained on, instead of 2,000 own random games as
in the [first player results](2026-12-05-world-model-as-player.md).
The experiment below measures everything fresh.

## The experiment

`experiments/teacher_ladder.sh`: the ladder (50 games per rung) for

* **A** world model and critic from random games only,
* **B** the same world model, critic from random + teacher games,
* **C** world model and critic both from random + teacher games.

Results: [next note](2026-12-05-teacher-ladder.md).
