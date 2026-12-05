# The right first move does not look best

**Context:** `plan --trace 3` (`2703ce3`) shows the three best imagined
sequences at every search depth. Two traces so far: the CI run of
`2703ce3` (puzzle 1) and the demo recording in `docs/recordings/`
(puzzle 0), both with the 3-step model and beam width 64.

## Observation

Recorded demo, puzzle 0, known solution
White 4 → 7, Black 14 → 13, White 19 → 18:

| Depth | Best candidate      | Known solution's start | Its rank |
|------:|---------------------|------------------------|---------:|
| 1     | 4 → 3 (0.463)       | 4 → 7 (0.641)          | 3        |
| 2     | 4 → 3, … (0.395)    | 4 → 7, … (0.490)       | 3        |
| 3     | the solution (0.074)| the solution (0.074)   | 1        |

At depth 3, the two top candidates both reach the goal: the known
solution (0.074) and its transposition with White's moves swapped
(0.075). The third candidate is far behind (0.343).

CI run, puzzle 1: the best first move (11 → 6) is not part of any
solution, and the known solution's first move (21 → 22) is not even
among the three best at depth 1. At depth 3, again both orders of
White's moves lead the list (0.085 and 0.090).

## Interpretation

* **The goal is only recognisable at full depth.** After one or two
  imagined moves, the distance to the goal is a weak guide: moves that
  look closer early on lead nowhere. Once the complete sequence is
  imagined, the right answers stand out clearly.
* **That is why we search.** In both examples, a greedy planner that
  always continues with the best-looking move would have failed. The
  beam keeps enough alternatives alive until the goal can be seen.
* The transpositions from the
  [earlier note](2026-12-05-planner-transpositions.md) show up again:
  the model ranks both orders almost equally, as it should.

## Consequence

Keep beam search. For the talk, the trace is a good way to show what
"planning in latent space" means in practice: candidates, distances,
and the moment the goal appears.

## Open questions

* How small can the beam be before success drops? (Beam widths 1, 4,
  16, 64 on the same 100 puzzles.)
* Is the weak signal at intermediate depths inherent, or could a
  value-like estimate of "progress towards the goal" be learned?
