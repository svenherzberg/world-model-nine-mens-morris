# Multi-step training: fewer planner failures, stable training

**Context:** all planner failures were model errors
([previous note](2026-12-05-planner-failures.md)). The suspected cause:
the predictor was trained on single steps but chained three times
during planning. Commit `98cbfaf` trains it on rollouts instead: it
imagines several consecutive moves of a game, each from its own
previous prediction, and every step is compared with the target
encoder's latent of the real position.

**Experiment:** `experiments/rollout_steps.sh`, run on GitHub Actions
(run `47487328583`). Same data for both models, and the same 100
puzzles per horizon (seed 0).

## Observation

Training:

|                                    | 1-step        | 3-step         |
|------------------------------------|---------------|----------------|
| Best epoch                         | 14            | 20             |
| Successor acc, best epoch          | 93.5%         | 100.0%         |
| Successor acc, epoch 20            | 89.0%         | 100.0%         |
| Val loss (single step), best epoch | 0.0006        | 0.0002         |
| Latent std, epoch 10 to 20         | 0.141 → 0.215 | 0.126 → 0.127  |

Planning, puzzles solved out of 100:

| Horizon | 1-step model | 3-step model |
|--------:|-------------:|-------------:|
| 1       | 100          | 100          |
| 2       | 90           | 90           |
| 3       | 72           | 84           |

As before, every failure is a model error; there are no search errors.

## Interpretation

* **Training the way the model is used pays off.** At horizon 3, the
  failures drop from 28 to 16.
* **Training became stable.** The late drop of the first training run
  ([note](2026-12-05-first-training-run.md)) is gone, the latent spread
  stays constant, and even the single-step validation loss is lower.
  Our guess: errors that compound over several steps are punished, so
  the latent space has to stay consistent. Not verified.
* **20 puzzles were too few.** The CI run with 20 puzzles showed 13 vs.
  18 solved (65% vs. 90%); on 100 puzzles it is 72% vs. 84%. Smaller,
  but still clear.
* **Horizon 2 is suspicious.** Both models fail exactly 10 of 100. If
  these are the same puzzles, the cause may be systematic (puzzle
  type, removals, encoding) rather than model quality.
* **The successor accuracy is used up.** At 100% it can no longer pick
  the best epoch. With 3-step training, the last epoch happened to be
  the best, but that is luck, not a rule.

## Consequence

Multi-step training (3 steps) is the new default; `--rollout-steps 1`
reproduces the old behaviour. Training gets only slightly slower:
the full CI run (generate, train, plan) took about two minutes instead
of one and a half.

## Open questions

* Which ten horizon-2 puzzles fail, and are they the same for both
  models?
* A harder selection metric: e.g. successor accuracy after two or three
  imagined steps, or puzzle success on held-out positions.
* Does training with more steps than the planning horizon (e.g. 5)
  help horizon 3 further?
