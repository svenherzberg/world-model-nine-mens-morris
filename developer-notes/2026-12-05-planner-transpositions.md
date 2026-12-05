# The planner reorders moves

**Context:** first planning runs on GitHub Actions, horizon 3, beam
width 64 (`python -m morris_world_model plan --show 2`).

## Observation

In the second example puzzle, the known solution and the model's plan
differ, yet both reach exactly the goal position:

| Known solution        | Model's plan          |
|-----------------------|-----------------------|
| White moves 21 -> 22  | White moves 7 -> 6    |
| Black moves 3 -> 10   | Black moves 3 -> 10   |
| White moves 7 -> 6    | White moves 21 -> 22  |

This is not a new move. It is a **transposition**: White's two moves
do not interact, so their order does not matter on the real board.

With the epoch-14 model (`deac701`), the planner transposes the first
example as well (White 4 -> 7 and 19 -> 18 swapped).

The interesting part is the imagined distance to the goal:

| Model        | Puzzle | Known solution | Plan  |
|--------------|-------:|---------------:|------:|
| epoch 20     | 2      | 0.412          | 0.363 |
| epoch 14     | 1      | 0.243          | 0.233 |
| epoch 14     | 2      | 0.283          | 0.280 |

## Interpretation

On the real board, both orders lead to the identical position. In the
model's imagination they do not: the imagined latents differ, and the
planner simply picks the order the model imagines slightly closer to
the goal. A perfect world model would give both orders the same
latent. The gap is a direct measure of how imagination errors add up
along a sequence and depend on the order of steps.

For puzzle 2, the gap between the two orders shrinks from 0.049
(epoch 20) to 0.003 (epoch 14). In these two examples, the better
model is more consistent across orders, not just more accurate per
step. Two examples are not proof; worth measuring on more puzzles.

## Consequence

Good material for the "model in action" part of the talk:

* The model was never told that independent moves commute, yet it
  finds sequences in a different order that are just as valid.
* At the same time, the imagined distances show that its imagination
  is not perfect, even when the plan is right.

## Open questions

* How often are successful plans transpositions of the known solution
  rather than the same sequence?
* Does the imagined distance of the exact goal position shrink towards
  zero with more training or multi-step training?
