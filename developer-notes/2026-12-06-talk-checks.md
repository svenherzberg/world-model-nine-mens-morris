# Checks before the talk: latent space, varied openings, a small LLM, 12 moves

**Context:** some claims the talk makes rested on less than they
should. Each got an experiment on branch `talk-checks`; the scripts
are listed in [experiments/README.md](../experiments/README.md).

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

## 3. A small LLM, and 12 moves

`experiments/llm_small.sh`, run `47628530872`. The run stopped when the
API credit was used up (HTTP 400, "credit balance is too low"), after
Haiku's puzzles with 1 to 3 moves. After a top-up the rest ran on
6 December: `experiments/llm_haiku_long.sh` (run `47637651116`) and
`experiments/llm_sonnet_12.sh` (run `47637653175`). Every horizon
starts from the same seed, so all models get the same puzzles.

**Claude Haiku 5.5**, the same 100 puzzles per horizon as Sonnet, no
tools, up to 16,000 output tokens:

| Moves | Haiku | Sonnet (5 Dec) | Haiku: time, output tokens per puzzle |
|------:|------:|---------------:|--------------------------------------:|
| 1     | 100   | 100            | 2.2 s, 370                            |
| 2     | 100   | 100            | 3.4 s, 670                            |
| 3     | 97    | 100            | 5.7 s, 1,170                          |

About 1,220 input tokens per puzzle. A small, fast model plans these
short puzzles almost as well; its answer times are close to Sonnet's
(2.2, 3.9 and 5.9 s), so the gap to the world model's milliseconds
stays the same.

**The world model with 12 moves**, 50 puzzles:

| Beam width | Solved | Search errors | Model errors | Time per puzzle |
|-----------:|-------:|--------------:|-------------:|----------------:|
| 64         | 30%    | 30            | 5            | 47 ms           |
| 1,024      | 52%    | 18            | 6            | 0.7 s           |

At 12 moves the world model's planning breaks down, mostly in the
search: the beam drops the right sequence long before the end.

**All three on longer puzzles**, 50 each (Sonnet at 4 and 8 moves and
the world model at 4 and 8 from 5 December, same puzzles):

| Moves | Sonnet       | Haiku        | World model, beam 64 | beam 1,024    |
|------:|-------------:|-------------:|---------------------:|--------------:|
| 4     | 98% · 7.4 s  | 98% · 6.7 s  | 96% · 10 ms          |               |
| 8     | 92% · 16.0 s | 84% · 16.3 s | 72% · 26 ms          | 84% · 308 ms  |
| 12    | 96% · 40.6 s | 76% · 39.1 s | 30% · 47 ms          | 52% · 0.7 s   |

Output tokens per puzzle at 12 moves: Sonnet 5,100, Haiku 8,100 on
average; both hit the 16,000 limit at least once. Input about 1,220.

* **Sonnet does not break down at 12 moves.** 96% is within the noise
  of 50 puzzles from 92% at 8. Its two failures: one answer that could
  not be parsed, one illegal move.
* **Haiku does:** 98, 84, 76%. At 12 moves 8 answers could not be
  parsed and 3 contained an illegal move. It writes more than Sonnet
  and is no faster: a small model is cheaper, not quicker, at long
  plans.
* **The world model breaks down first**, and mostly in its search (18
  of 24 failures at beam 1,024). It stays about 60 times faster than
  the LLMs with its widest beam, about 850 times with the default
  beam.
* **Cost per puzzle at 12 moves:** Sonnet about 5 cents ($2 / $10 per
  million input / output tokens), Haiku about 0.4 cents ($0.10 /
  $0.50), the world model nothing but CPU time. The two reruns cost
  about $3, $2.67 of it for Sonnet.
* **For the talk:** the framing from 5 December holds and gets
  sharper. On these puzzles a frontier LLM is the better planner at
  every horizon tested; the limit of planning in text shows up in the
  smaller model, not in the method. The world model's case is speed,
  cost and size, and its weakness at long horizons is mostly its
  search. The scale caveat stands: a 1.4 MB demo model against
  frontier LLMs.

## 4. t-SNE: same information as the board, but a different geometry

`experiments/latent_tsne.sh`, run `47636240576`, figure
[`docs/figures/latent_tsne.png`](../docs/figures/latent_tsne.png): t-SNE
maps of the raw board features, the trained world model and an
untrained model of the same shape, on the same 5,000 positions.

* **Raw board and untrained model look alike.** Only the placing phase
  forms a cluster of its own; material and outcome are scattered all
  over the map.
* **The trained model arranges its whole space by material:** Black
  ahead in one region, White ahead in another, with a smooth gradient
  between, and how the game ended follows the same split.
* With section 1: the trained latent space holds the same information
  as the board (linear probes), but in a different geometry. For the
  model, positions are close when the same side is ahead, not when the
  stones stand in similar places. That is the picture for the talk's
  "what the latent space looks like" slide, with the two controls
  beside it.
* Caveat: t-SNE keeps neighbourhoods, not distances; the regions can
  be read, the space between them cannot. All three maps use the same
  settings and seed.
