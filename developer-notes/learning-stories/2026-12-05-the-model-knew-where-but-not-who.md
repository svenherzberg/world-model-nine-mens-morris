# The model knew where, but not who

*A learning story from building a world model for Nine Men's Morris.
The technical details are in
[the horizon-2 note](../2026-12-05-horizon-2-failures.md).*

## Where we stood

The world model could plan. Given a start position and a goal two or
three moves away, it imagined move sequences in latent space and
picked the one that ended closest to the goal. We had just switched to
multi-step training, and the results looked like a success story:
puzzles three moves deep went from 72 to 84 out of 100.

One number did not move at all. Puzzles two moves deep stayed at
exactly 90 out of 100, for the old model and for the new one.

## The clue

Two differently trained models, the same number of failures. If the
model were simply not good enough, better training should have helped
at least a little. A number that does not react to a better model
points to something else: a systematic error.

## Looking closer

We gave the planning demo a way to show every failed puzzle in full:
the position the plan really ends in, how it differs from the goal,
and two distances:

* the **imagined** distance: how close the model *thinks* the plan
  gets to the goal,
* the **encoded** distance: how far the real end position is from the
  goal in the model's latent space.

The second one asks: can the model *see* the difference? The first
one asks: can it *imagine* it?

## The discovery

Almost every failure looked the same. Puzzle 10:

```
Goal:   Black on point 0, White on point 10
Plan:   White on point 0, Black on point 10
```

The right points, the right pieces, only the colours were swapped.
The model imagined both versions as equally good (0.184 vs. 0.182).
Yet the real end positions were clearly apart in latent space.

So the model could *see* that the two positions differ. It just could
not *imagine* which one a move sequence leads to.

## The cause

A move was encoded as "place a piece on point 0". Not *who* places
it. From a real position, the model could tell whose turn it was. But
in imagination, after one imagined move, it had to carry that
information along in its own prediction, and it got lost. The model
knew *where* pieces would appear, but no longer *who* they belonged to.

## The fix

The player became part of the move: "White places on 0" and "Black
places on 0" are now different actions. A small change in the
representation, nothing else.

| Moves to the goal | Before | After |
|------------------:|-------:|------:|
| 2                 | 90     | 100   |
| 3                 | 72     | 94    |

(Puzzles solved out of 100, single-step training.)

## The twist

The fix did not only solve the puzzles. It also overturned two of our
earlier conclusions:

1. **The late accuracy drop in the first training run.** We had blamed
   the learning rate and the EMA target encoder. With the player in
   the move, training simply keeps improving to the last epoch. The
   real cause was the same missing information.
2. **The big win of multi-step training.** Most of it was the model
   working around the missing player. With the fix, single-step and
   multi-step training are almost equal (94 vs. 95).

The "success story" from before was partly a model compensating for a
bug in our representation.

## What we learned

1. **When different models fail in the same way, suspect the setup,
   not the model.** A number that does not react to better training
   is a signal.
2. **Separate seeing from imagining.** Can the encoder tell two
   situations apart? Can the predictor imagine which one an action
   leads to? These are different questions with different fixes.
3. **What goes into the action is part of the model.** Every piece of
   information you leave out has to be carried along in the latent
   state, and in imagination that is exactly where it gets lost.
4. **After a fix, re-check what you concluded before.** An improvement
   that looked like the result of a clever training trick was really
   compensation for a missing input.
5. **Keep the wrong turns.** Our notes are never rewritten, so the
   wrong hypotheses are still there. They are part of the lesson.

## For the talk

A possible sequence of four slides:

1. "Same failures, different models": the stubborn 90 out of 100.
2. Puzzle 10, goal and plan side by side: spot the difference.
3. "Seeing vs. imagining": encoded distance large, imagined distances
   equal.
4. The one-line cause and the before/after table, then the twist.
