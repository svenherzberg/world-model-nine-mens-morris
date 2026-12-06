# The opponent nobody trained for

*A learning story from trying to make the world-model player as strong
as possible. The technical details are in
[the stronger player note](../2026-12-05-stronger-player.md).*

## Where we stood

The model played Nine Men's Morris with its world model and a critic,
looking two turns ahead. Against a simple alpha-beta engine that
looks two moves ahead it scored about 20%. The task: make it as strong
as possible, without giving it rules or copying the engine's
evaluation.

## The ideas that looked good

A better critic seemed the obvious lever. Counting draws as one half
raised its accuracy in naming the winner from 76% to 79%. Training it
on imagined positions, exactly what it judges during the search,
should have closed a gap. Neither changed a single point of playing
strength. A critic that is better on its validation set is not
necessarily a better advisor for a search.

## What worked

Two things moved the numbers. A world model that had also seen games
of real play, not only random ones. And a classic trick from chess
engines: at the edge of the search, keep looking along moves that
close a mill. Against the one-move engine the model went from 57% to
84% of the points, against the two-move engine from 17% to 29%.

## The surprise

From the start, one opponent was kept out of every decision: the
engine looking three moves ahead. It was only ever used to measure.
Against it, the new player was *worse*: 24% instead of 45%. The old
player had drawn 88 of 100 games; the new one lost 55, often quickly.

The cause was not the new networks. Without the extra tactical search
they held the three-move engine just as well as the old ones. It was
the tactical search itself: following its own chances to take a
stone, the model walked into lines an opponent looking one move
further punishes. Against weaker engines that boldness pays; against
a stronger one it costs.

## What we take from it

* **Keep an opponent you never optimise against.** Every choice was
  made against the one- and two-move engines. Only the untouched
  three-move engine showed the price of those choices.
* **Report the whole table, not the best row.** "84% against depth 1"
  is true, and so is "24% against depth 3". The average over all
  three (46% against 40% before) is the honest headline.
* **Better on paper is not better in play.** The critic's accuracy
  went up while the play stayed the same; the search's tactics went
  up while the play got worse against one opponent. Measure the thing
  you care about, playing strength, directly.

## Epilogue, a day later: count your games

The weakness against depth 3 turned out to be mostly a measurement
artifact. Those 100 games had no random moves at the start, so their
only variety came from the engine breaking ties, and the new player's
100 games against depth 3 held just 39 different ones: it lost the
same few lines over and over. With two random opening moves per side,
every game differs, and the new player scores 50% against depth 3
against the old player's 44%, and is better against every opponent
([talk checks](../2026-12-06-talk-checks.md)).

So the lesson grows by one line: **an untouched opponent only tells
the truth if the games against it are many and different.** Count the
distinct games before trusting a percentage.
