# Design decisions of the first version

**Context:** first implementation of data generation, model, training
and planner (commits `ad70012` and `639e7fc`).

## Own rules engine instead of OpenSpiel

OpenSpiel ships Nine Men's Morris, but it is a C++ library with Python
bindings. A small pure-Python engine (`game.py`, under 250 lines) can
be tested anywhere, has no build dependencies and can be shown on a
slide. The engine is only used to generate games, list legal moves and
check results. The model never sees it.

## The state is more than the board

The talk outline says "24 positions, three values". That is not enough
for a learnable dynamics model: the same board can have different
successors depending on

* who is to move,
* how many pieces each player still has in hand (placing phase),
* whether the player to move has just closed a mill and must remove
  a piece.

The encoding therefore adds four numbers to the 24 x 3 one-hot board
(`encoding.py`). Without them, the predictor would be asked to predict
different outcomes for identical inputs.

## Removing a piece is its own action

Closing a mill takes two actions: the move, then a REMOVE action by the
same player. This keeps the action space flat (624 ids: 24 placements,
576 moves, 24 removals) and every transition small.

## The predictor learns the change, not the state

`predictor(latent, action) = latent + mlp(latent, action)`. A move
changes one or two points, so most of the next latent equals the
current one. Predicting the difference is the easier problem.

## Train/validation split by game

Rows of the same game are highly correlated. Splitting by game keeps
near-identical positions out of both sets at once.

## Planning plans both players

The planner searches sequences of moves for both sides to reach a goal
position. It answers "how do I get from here to there?", not "how do I
win?". A forced win would need to consider every opponent reply, which
a single imagined path cannot do (and neither can an LLM).

## Engine for legality only

During planning, the rules engine lists the legal moves of each
candidate position. Where a move leads is never looked up: the latent
of a candidate is always the predictor's output, never a re-encoding
of the real position. To say in the talk: the model learns the
dynamics without rules; which moves are allowed comes from the engine.
