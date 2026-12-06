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

## Longer puzzles: the LLM does not break down

`experiments/llm_long.sh` (run `47561760631`) and
`experiments/beam_long.sh` (run `47564848786`), branch
`llm-comparison`: 50 puzzles each with 4, 6 and 8 actions between
start and goal, the same for both; the LLM may write up to 16,000
tokens. Time per puzzle measured directly now.

| Actions | World model (beam 64) | beam 256 | beam 1024 | LLM |
|--------:|----------------------:|---------:|----------:|----:|
| 4       | 96% · 10 ms           |          |           | 98% · 7.4 s |
| 6       | 74% · 18 ms           | 90% · 54 ms | 92% · 177 ms | 98% · 12.5 s |
| 8       | 72% · 26 ms           | 82% · 83 ms | 84% · 308 ms | 92% · 16.0 s |
| 12      | 30% · 47 ms           |          | 52% · 0.7 s | 96% · 40.6 s |

LLM tokens per puzzle: about 1,220 in; 930, 1,600 and 2,070 out on
average for 4, 6 and 8 actions, at most 4,470. The 12-action row was
added on 6 December, together with Claude Haiku on 4, 8 and 12
actions (98, 84 and 76%): see
[Checks before the talk](2026-12-06-talk-checks.md#3-a-small-llm-and-12-moves).

* **The LLM is better at long puzzles** and stays above 90%. Every one
  of its failures is an illegal move (1, 1 and 4): it occasionally
  believes a move is allowed that is not. The world model's planner
  only ever tries legal moves, because the referee lists them.
* **Half of the world model's failures were its search, not its
  imagination:** a wider beam takes it from 74% to 92% (6 actions) and
  from 72% to 84% (8 actions). What remains are model errors: over
  eight steps, small errors of imagination add up.
* **Speed:** with the default beam the world model is about 600 to
  700 times faster; with the widest beam still 50 to 70 times, on a
  laptop CPU against an API.
* **Scale:** a 1.4 MB model trained in minutes against a frontier
  LLM. The world model's weakness on long puzzles says something about
  this small demo model, not about world models in general.

## Consequences

* **Proposal (before 20 December):** drop "cannot" and "structural
  limitation". A framing the data supports: *both can plan. An LLM
  plans by writing about the future: accurate, but seconds and
  thousands of tokens per plan. A world model plans by simulating
  it: milliseconds on a laptop, a megabyte of weights.* When to use
  which is then a question of how many plans you need, how fast, and
  where they must run: a game engine or a robot that evaluates
  thousands of futures per decision cannot wait seconds for each.
* Learning story: [Twenty minutes of API calls](learning-stories/2026-12-05-twenty-minutes-of-api-calls.md).
