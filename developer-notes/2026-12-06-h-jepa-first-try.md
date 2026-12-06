# H-JEPA, first try: two levels do not help yet

**Context:** after the [search budget](2026-12-06-search-budget.md)
experiment, model errors limit the world model at 12 moves. Planning
on several levels is LeCun's answer for long horizons, and 2026
brought two papers with code: HWM, hierarchical planning with latent
world models ([arXiv 2604.03208](https://arxiv.org/abs/2604.03208)),
and H-JEPA, end-to-end hierarchical JEPA world models
([arXiv 2610.06805](https://arxiv.org/abs/2610.06805)). Both work on
navigation and robot manipulation. Does the idea carry over to Nine
Men's Morris, as material for the talk's "where this goes"? Branch
`h-jepa`, commit `b521108`, `experiments/h_jepa.sh`, run
`47651195229`.

## What was built: the simplest version

* **Macro model** (`hierarchy.py`): one jump stands for four moves.
  An action encoder turns four move ids into a learned macro action
  (16 numbers); a predictor jumps from one latent to the latent four
  moves later. It lives in the frozen world model's latent space (one
  shared space, as in HWM; H-JEPA proper gives every level its own).
  Trained on 325,568 windows of 12 moves from the random and teacher
  games, three jumps per example, 20 epochs, a few minutes on the
  runner CPU. The checkpoint is printed in the run's log.
* **Planner on two levels** (`hierarchical_planning.py`):
  * *subgoals*: the cross-entropy method searches for three macro
    actions whose jumps end closest to the goal (1,024 samples, 64
    elites, 10 rounds); the latents after the first two jumps are
    subgoals, and the beam ranks each 4-move segment by its subgoal;
  * *reanchor*: at every segment end the latent is imagined anew by
    one jump from the segment start, so that errors add up over three
    jumps instead of twelve steps;
  * *both*.

Everything else as in the search budget runs: the same 50 puzzles per
length, merging at radius 0.05.

## Observation

**Imagination**, on the validation games (new to both levels):

| Moves | Single steps: distance to the real latent | Jumps | Two different positions | Real position nearest: single steps | Jumps |
|------:|------:|------:|------:|------:|------:|
| 4     | 0.065 | 0.072 | 0.339 | 98.6% | 98.4% |
| 8     | 0.099 | 0.094 | 0.341 | 97.7% | 97.7% |
| 12    | 0.130 | 0.110 | 0.343 | 96.0% | 96.3% |

"Nearest" means: the imagined latent lies closer to its own real
position than to any of the other 511 real positions of the batch.

**Planning**, success (time per puzzle):

| Moves | Beam  | Flat        | Subgoals    | Reanchor    | Both        |
|------:|------:|------------:|------------:|------------:|------------:|
| 12    | 1,024 | 68% (0.8 s) | 58% (0.8 s) | 64% (0.9 s) | 60% (0.9 s) |
| 12    | 64    | 42% (48 ms) | 24% (0.1 s) | 32% (56 ms) | 30% (0.1 s) |
| 8     | 1,024 | 84% (0.5 s) | 84% (0.5 s) | 86% (0.5 s) | 88% (0.5 s) |
| 8     | 64    | 78% (32 ms) | 76% (67 ms) | 80% (36 ms) | 74% (69 ms) |

Search errors at 12 moves rise with subgoals: 21 to 36 of 50 at beam
64, 8 to 13 at beam 1,024. With re-imagined segment ends, the share of
beam slots holding a copy of a position rises from 4% to 45% (beam
1,024, 12 moves), at the same merge radius.

**On the side:** merging alone at the default beam of 64 lifts 12
moves from 30% (search budget run) to 42%, and 8 moves from 72% (LLM
baseline run) to 78%, at the same speed. That answers an open
question of the search budget note.

With 50 puzzles one result has a standard error of about 6 points.

## Interpretation

* **The jump barely imagines better.** After 12 moves it lands a bit
  closer (0.110 against 0.130, about a third of the distance between
  two different positions), but the real position is the nearest one
  equally often. Along real games, twelve single steps are already
  precise. The model errors in the puzzles come from telling apart
  very similar positions, and the jump is no better at that.
* **Free subgoals mislead.** CEM finds macro actions whose jumps reach
  the goal in latent space, but macro actions are free vectors:
  nothing makes sure that real moves can reach the subgoals in
  between. The beam then follows subgoals that lie on no real path,
  and loses the right sequence more often. At 8 moves, with only one
  subgoal, it does no harm, but no good either.
* **Jumps are sensitive to move order.** Different orders of the same
  moves land farther apart after a jump than after single steps, so
  merging finds fewer copies. The macro model sees four moves as an
  ordered list; it has not learned that independent moves commute.
* **Why the papers fare better, probably:** in navigation and
  manipulation the states between start and goal form a smooth path,
  and an approximate subgoal is still useful. In Nine Men's Morris an
  exact position is the goal, and a position "roughly between" two
  others need not exist.

## Consequence

* For the talk: "where this goes" with an honest line. We tried the
  simplest form of hierarchical planning; on Nine Men's Morris it did
  not help yet. Hierarchy is not free: the hard part is subgoals that
  real moves can reach.
* Merging is worth turning on by default, also for the browser demo
  (beam 64); first check it in full games.
* Not done yet, the next ideas:
  * subgoals only from reachable positions: score the beam's real
    4-move candidates by how close the macro model gets from them to
    the goal (the coarse level as a cost-to-go), instead of free
    subgoals;
  * a macro encoder that treats move order as the board does;
  * a latent space of its own per level (H-JEPA proper).

## Open questions

* Would a coarse level that predicts something more abstract than the
  position (who is ahead, which mills are possible) give better
  subgoals?
* Is the beam of 64 with merging good enough to replace the default
  everywhere, including full games?
