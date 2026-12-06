# The LLM's time for the world model: search was the limit, now the model is

**Context:** at 12 moves Claude Sonnet solved 96% of the puzzles in
40.6 s each; the world model 52% in 0.7 s (beam 1,024), and 18 of its
24 failures were search errors
([checks before the talk](2026-12-06-talk-checks.md)). What does the
world model reach with more time, and is the time well spent? Branch
`search-budget`, commit `8dde940`: the planner can now merge
candidates it imagines close together (`--merge-radius`, decided in
latent space), and `plan` reports how much of the beam held positions
it already had. That share is counted on the real board for the
report only; the search never sees it.

Same 50 puzzles per length as the LLM (seed 0), pretrained networks
from `main`, GitHub runner CPU.

## Observation

**12 moves**, `experiments/search_budget.sh` (run `47645378731`) and
`experiments/search_merge.sh` (run `47645383187`):

| Beam   | Solved | Time per puzzle | Beam slots holding a copy | Model / search errors |
|-------:|-------:|----------------:|--------------------------:|----------------------:|
| 64     | 30%    | 0.05 s          | 58%                       | 5 / 30                |
| 256    | 36%    | 0.19 s          | 71%                       | 6 / 26                |
| 1,024  | 52%    | 0.76 s          | 80%                       | 6 / 18                |
| 4,096  | 62%    | 3.3 s           | 86%                       | 10 / 9                |
| 16,384 | 72%    | 12.5 s          | 90%                       | 10 / 4                |
| 65,536 | 72%    | 45 s            | 94%                       | 11 / 3                |

With merging:

| Beam  | Radius 0.02 | 0.05 | 0.1  | 0.2  | 0.4  | Time per puzzle |
|------:|------------:|-----:|-----:|-----:|-----:|----------------:|
| 1,024 | 66%         | 68%  | 68%  | 66%  | 16%  | 0.7 s           |
| 4,096 | 74%         | 70%  | 70%  | 72%  | 16%  | 3.1 s           |

From radius 0.05 on, almost no copies are left in the beam (under 7%
of the slots). At 0.4 merging swallows different positions too: the
search runs several times faster, on far fewer nodes, and loses the
right sequence in 42 of 50 puzzles.

**8 moves**, `experiments/search_budget_8.sh` (run `47645380946`):

| Beam   | Solved | Time per puzzle | Beam slots holding a copy | Model / search errors |
|-------:|-------:|----------------:|--------------------------:|----------------------:|
| 1,024  | 84%    | 0.31 s          |                           | (5 December)          |
| 4,096  | 88%    | 1.7 s           | 81%                       | 6 / 0                 |
| 16,384 | 92%    | 6.0 s           | 86%                       | 4 / 0                 |
| 65,536 | 92%    | 19 s            | 90%                       | 4 / 0                 |

**Against the LLMs** (same puzzles):

| Moves | Sonnet       | Haiku        | World model, LLM's time | World model, merged |
|------:|-------------:|-------------:|------------------------:|--------------------:|
| 8     | 92% · 16.0 s | 84% · 16.3 s | 92% · 6.0 s (beam 16k)  | not run             |
| 12    | 96% · 40.6 s | 76% · 39.1 s | 72% · 45 s (beam 65k)   | 74% · 3.0 s         |

With 50 puzzles one result has a standard error of about 6 points;
small differences, such as 68% against 72%, are noise.

## Interpretation

* **Most of the beam was copies.** Different move orders lead to the
  same position, and the model imagines them almost alike: from 58%
  of the slots at beam 64 to 94% at 65,536. Over all depths, only 6%
  of the slots of the widest beam held a position it did not already
  have.
* **Merging in latent space fixes that cheaply.** The model's own
  imagination is precise enough to recognise its copies: at radius
  0.05 to 0.2 the beam is nearly free of them, and merged beams match
  plain beams 16 times wider, in a fifteenth to an eighteenth of the
  time. Beam 1,024 merged (68%, 0.7 s)
  is as good as plain 16,384 (72%, 12.5 s); beam 4,096 merged (74%,
  3 s) as good as plain 65,536 (72%, 45 s).
* **With the LLM's time, the world model draws level at 8 moves and
  stays behind at 12.** At 8 moves 92%, like Sonnet, in 6 s instead
  of 16 s. At 12 moves 72 to 74%, about Haiku's 76%, against Sonnet's
  96%.
* **Now the model is the limit, not the search.** At 8 moves no
  search errors are left, at 12 moves three or four; 10 to 11 of 50
  failures are model errors: the model imagines a wrong end position
  at least as close to the goal as the right one. More search finds
  these wrong plans instead of fixing them, which is why the model
  errors grow as the search errors shrink. Over 12 imagined steps,
  small errors add up.

## Consequence

* For the talk: "give the world model the LLM's time" is a fair and
  strong slide. It also shows the next lesson: once the search is
  good enough, the quality of imagination decides.
* Merging is worth keeping. It is off by default (`merge_radius` 0)
  until it has been checked at the default beam of 64 and in full
  games.
* The next levers attack model errors, not the search: a learned
  distance to the goal instead of the plain latent distance, a model
  trained on longer rollouts, or planning in shorter imagined pieces
  with subgoals (hierarchical planning, H-JEPA).

## Open questions

* Does merging help as much at 8 moves, and at beam 64 in the browser
  demo?
* Which of the model errors are imagination (the predicted latent is
  wrong) and which are the distance (the right latent, but the wrong
  position looks closer)?
