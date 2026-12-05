# Horizon-2 failures: the model swapped the colours

**Context:** both models failed exactly 10 of 100 horizon-2 puzzles
([previous note](2026-12-05-multi-step-training.md)). Same puzzles?
Something systematic?

**Method:** the planning demo got `--show-failures` (`20789ca`): every
failed puzzle with its number, the position the plan really ends in,
the differences to the goal and the encoded distance between the two.
Experiment `experiments/horizon2_failures.sh` (`8814e6a`), GitHub
Actions run `47488375109`.

## Observation

Failed puzzles:

* 1-step model: 10, 22, 24, 49, 77, 80, 81, 89, 96, 98
* 3-step model: 10, 22, 26, 49, 58, 78, 80, 81, 89, 98

Seven of them are the same for both models. And almost every failure
looks the same: **the plan puts pieces on the right points, but with
the colours swapped.** Puzzle 10:

| Known solution        | Plan                   |
|-----------------------|------------------------|
| Black places on 0     | Black places on 10     |
| White places on 10    | White places on 0      |

Goal: Black on 0, White on 10. Plan result: White on 0, Black on 10.

* 3-step model: all 10 failures are colour swaps on two points (two of
  them with a mill, so whose turn it is differs as well).
* 1-step model: 8 of 10 are colour swaps; one plan stops after one
  move, one is different.

The model imagines both orders as almost equally close to the goal
(puzzle 10, 3-step model: 0.184 for the solution, 0.182 for the
swapped plan). But the real end positions are clearly apart in latent
space (encoded distance 0.23 to 0.77). So the encoder can tell them
apart; the **imagination** cannot.

## Cause

An action id said "place on point 0", not *who* places. The predictor
had to infer whose turn it is from its own imagined latent. From a
real position that works (93.5% to 100% successor accuracy), but after one
imagined move that information is too weak, and the predictor no
longer knows which colour the next piece has.

## Fix

The player is now part of the action (`fc54a58`): "White places on 4"
and "Black places on 4" are different actions, 1,248 ids instead of
624. The planner gets the player from the rules engine, together with
the list of legal moves.

## Result

Experiment `experiments/rollout_steps.sh`, run `47488911540`, puzzles
solved out of 100:

| Horizon | 1-step before | 1-step after | 3-step before | 3-step after |
|--------:|--------------:|-------------:|--------------:|-------------:|
| 1       | 100           | 100          | 100           | 100          |
| 2       | 90            | **100**      | 90            | **100**      |
| 3       | 72            | **94**       | 84            | **95**       |

Training, 1-step model:

|                           | before      | after       |
|---------------------------|-------------|-------------|
| Best epoch                | 14          | 20          |
| Successor acc, epoch 20   | 89.0%       | 99.2%       |
| Val loss, epoch 20        | 0.0009      | 0.0001      |

## Interpretation

* The missing player explains every horizon-2 failure and most of
  the horizon-3 failures.
* It most likely also explains the **late accuracy drop** of the first
  training run ([note](2026-12-05-first-training-run.md)). With the
  player in the action, single-step training improves up to the last
  epoch. Our earlier guess (learning rate too high, EMA drift) was
  probably wrong.
* **Multi-step training mattered less than we thought.** Its large
  gain at horizon 3 (72 → 84) was mostly the model working around the
  missing player. With the fix, 1-step and 3-step models are close
  (94 vs. 95), which is within the noise of 100 puzzles.

## Consequence

* Keep the player in the action.
* Keep 3-step training as default for now: it does no harm and matches
  how the predictor is used. Worth re-checking on more puzzles.

For the talk: a good debugging story. The model put the right pieces
on the right points, only in the wrong colours, because we had never
told it who moves. What goes into the action is part of the model.

## Open questions

* What do the remaining 5 to 6 horizon-3 failures have in common?
* Is the 1-step vs. 3-step difference real? Needs more puzzles or
  several seeds.
