# Preparing the demo: macOS, recording, and small traps

**Context:** the talk needs code that runs on the audience's laptops,
a live demo and a recording as fallback (`d9f69b5`, `a21633d`,
`c03e981`, `a064a2d`).

## Observation

* **macOS works.** On GitHub's Apple Silicon runner, PyTorch installs
  straight from PyPI (no special index), all tests pass in about 13
  seconds, and the smoke run (100 games, 2 epochs, 5 puzzles, latent
  report) completes. One harmless warning: the runner's virtual GPU
  does not support Metal 2.0, so MPS is skipped; we train on the CPU
  anyway.
* **The smoke run found a bug in the analysis.** With only 20 games,
  the test set of decided games contained a single outcome, and the
  probe reported "chance 100%". Probes now report n/a when there are
  not two classes to tell apart (`fd40eb5`).
* **The first recording showed the CI runner's interpreter path** in
  every prompt line (`/opt/hostedtoolcache/.../python -m ...`). The
  recorder now displays `python` instead (`ab6e66f`).
* **`.gitignore` was too broad.** The pattern `figures/` also matched
  `docs/figures/`, where the curated figure belongs. Generated folders
  are now ignored only in the repository root (`c132cb6`).
* **Getting files out of CI.** Artifacts are uploaded for download in
  the GitHub UI. The assets script additionally prints them
  base64-encoded into the job log, because artifact downloads were not
  reachable from the environment the assistant works in.

## Interpretation

Small runs are good tests: the macOS smoke run with tiny settings hit
an edge case the full runs never did. And every generated artifact is
worth one look before it goes into a talk.

## Consequence

* CI runs on Linux (full) and macOS (smoke) for every push.
* The demo (`demo/talk_demo.py`) can pause between steps and reuse a
  trained model; `--record` produces the fallback recording.
* Still to do by hand: run the demo once on the actual presentation
  laptop.
