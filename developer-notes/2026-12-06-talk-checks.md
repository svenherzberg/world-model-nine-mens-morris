# Checks before the talk: latent space, a small LLM, varied openings

**Context:** three claims the talk makes rested on less than they
should. Each got one experiment on branch `talk-checks`.

## 1. The latent space: learned, but not more than the board shows

The talk shows that the latent space separates winning from losing
positions. Would random features of the same shape do that too?
`experiments/latent_control.sh`, run `47628529044`: linear probes on
5,000 positions from 200 new random games.

| Linear probe on            | Phase | Material (R²) | Who wins |
|----------------------------|------:|--------------:|---------:|
| Raw board features         | 92%   | 1.00          | 86%      |
| Trained world model        | 91%   | 0.99          | 87%      |
| Untrained model, same shape| 88%   | 0.26          | 68%      |
| Chance                     | 84%   |               | 51%      |

* **The structure is learned.** A randomly initialised model of the
  same shape keeps little of material (R² 0.26) and of who wins (68%);
  the trained one keeps nearly all of it.
* **But it is not discovered.** The raw board features already show
  both linearly: material is simply the count of stones, and in random
  games the side with more stones usually wins. The world model keeps
  what the board shows, in a space where it can plan; it finds nothing
  the board does not already show.
* **For the talk:** say "the world model keeps material and the
  likely winner readable in its latent space; a random network of the
  same shape loses most of it", not "it discovered who is winning".

## 2. Varied openings: the depth-3 weakness was mostly a few repeated games

Without random moves at the start, a match's variety comes only from
the engine breaking ties. `experiments/varied_openings.sh`, run
`47628532444`: the networks of `first-player` (lookahead 2) and of
today (lookahead 2, quiescence 2), without and with two random
opening actions per side, the same openings for both. Every match now
counts its distinct games.

| Against            | first-player | today | distinct games (today) | first-player, varied | today, varied |
|--------------------|-------------:|------:|-----------------------:|---------------------:|--------------:|
| Alpha-beta depth 1 | 57%          | 84%   | 95 of 100              | 49%                  | **82%**       |
| Alpha-beta depth 2 | 17%          | 29%   | 185 of 200             | 26%                  | **54%**       |
| Alpha-beta depth 3 | 45%          | 24%   | **39 of 100**          | 44%                  | **50%**       |
| Average            | 40%          | 46%   |                        | 40%                  | **62%**       |

* **Against depth 3, today's player played only 39 different games**
  in 100: it kept walking into the same few losing lines. With varied
  openings every game differs, and it scores 50% against 44% for the
  first player, about even within the noise of 100 games.
* **With varied openings the new player is better against every
  opponent**, by 33, 28 and 6 points, 22 points on average.
* The numbers without openings stay true for those exact games; they
  just say less than they seemed to. From now on, compare players with
  varied openings and report the distinct games.
* This revises the learning story
  [The opponent nobody trained for](learning-stories/2026-12-05-the-opponent-nobody-trained-for.md),
  which now has an epilogue.
