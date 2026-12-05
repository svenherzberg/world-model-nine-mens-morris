# LLM baseline: the LLM solves the puzzles too

**Context:** the talk's proposal opens with the claim that an LLM
produces text that looks like a plan but cannot check whether it
works, "a structural limitation, not a capability gap". The baseline
([design](2026-12-05-llm-baseline-design.md)) puts exactly the world
model's puzzles to an LLM, as text, without tools.

**Run:** `experiments/llm_baseline.sh`, GitHub Actions run
`47552865224`, on `main` after the merge (`909c139`): Claude Sonnet
5.5 (`claude-sonnet-5-5`), at most 4,096 output tokens, free
reasoning in text, 100 puzzles per horizon, the same ones (seed 0)
the world model solved in the same run.

## Result

| Horizon | World model | LLM | LLM: all actions legal |
|--------:|------------:|----:|-----------------------:|
| 1       | 100 / 100   | 100 / 100 | 100 |
| 2       | 100 / 100   | 100 / 100 | 100 |
| 3       | 98 / 100    | 100 / 100 | 100 |

## Speed and size

| | World model | LLM |
|---|---|---|
| Time per puzzle | under 20 ms* | 2.2 s (h1), 3.9 s (h2), 5.9 s (h3) |
| 300 puzzles | a few seconds | 20 minutes |
| Runs on | laptop CPU, or in the browser | API request per puzzle |
| Size | 1.4 MB (0.9 MB as numpy) | a large model behind an API |

\*Upper bound from the log: each `plan` run, model loading included,
took about 2 s for 100 puzzles. LLM times are the API's answer times,
one request after the other, network included. Tokens were not
recorded in this run; since `b40f5f3` (branch `llm-comparison`)
both time per puzzle and tokens are measured.

## Interpretation

* **The claim does not hold for these puzzles.** Reasoning in text,
  the LLM finds a move sequence to the goal every time, and every
  move is legal: it does track the consequences of moves, in words.
  A larger model or a better prompt is not needed; this one suffices.
* **The difference is cost, not ability:** at least a hundred times
  faster (precise numbers come with the next run), a model that fits
  on a phone, no network.
* The world model's two failures at horizon 3 are model errors (it
  imagines a wrong position closer to the goal), the same kind as in
  the [horizon-2 story](learning-stories/2026-12-05-the-model-knew-where-but-not-who.md).

## Consequences

* **Proposal (before 20 December):** drop "cannot" and "structural
  limitation". A framing the data supports: *both can plan; an LLM
  plans by writing about the future, a world model by simulating it,
  more than a hundred times faster, on a laptop.*
* **Next:** longer horizons (4, 6, 8), to see whether and where the
  LLM's planning in text breaks down, with time and tokens measured.
