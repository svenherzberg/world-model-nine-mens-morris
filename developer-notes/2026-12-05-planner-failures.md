# Why the planner fails: the model, not the search

**Context:** 20 random puzzles, horizon 3, beam width 64, on GitHub
Actions.

## Observation

| Commit    | Model    | Solved        | Model errors | Search errors |
|-----------|----------|---------------|-------------:|--------------:|
| `639e7fc` | epoch 20 | 13 / 20 (65%) | not measured | not measured  |
| `deac701` | epoch 14 | 13 / 20 (65%) | 7            | 0             |

A failure counts as a **model error** if the model imagines its wrong
plan at least as close to the goal as the known solution. Otherwise it
is a **search error**: the beam search dropped the better sequence on
the way (`demo.py`, `_is_model_error`).

## Interpretation

* All seven failures are model errors. A wider beam or a better search
  would not have solved a single one: the model itself prefers the
  wrong answer.
* Keeping the best epoch raised the one-step successor accuracy from
  89.0% to 93.5% and lowered the imagined distances (see the
  transposition note), but did not solve more puzzles.
* So the bottleneck is multi-step imagination. The predictor is only
  trained on single steps, starting from encoder latents. In planning
  it is fed its own predictions three times in a row, and the errors
  add up.

## Consequence

Next experiment: train the predictor on multi-step rollouts as well
(predict two or three steps ahead from its own predictions and compare
with the target encoder at each step). This matches how it is used in
planning.

## Open questions

* Success rate for horizon 1 and 2: where does it break down?
* Does multi-step training fix the failures, or do they cluster in a
  game phase (e.g. removals, flying)?
* 20 puzzles is a small sample; use 100 or more before drawing
  conclusions from small differences.
