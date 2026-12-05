#!/usr/bin/env bash
# Which horizon-2 puzzles fail, and are they the same for both models?
#
# Trains the 1-step and the 3-step model exactly as in rollout_steps.sh
# (same seeds, same data) and prints every failed horizon-2 puzzle.
# Results: developer-notes/2026-12-05-horizon-2-failures.md
set -euo pipefail

python -m morris_world_model generate

for steps in 1 3; do
  checkpoint="checkpoints/rollout_${steps}.pt"
  echo "=== training with ${steps}-step rollouts ==="
  python -m morris_world_model train \
    --rollout-steps "${steps}" --checkpoint "${checkpoint}"
  echo "=== ${steps}-step model, horizon 2, failures ==="
  python -m morris_world_model plan --checkpoint "${checkpoint}" \
    --horizon 2 --puzzles 100 --show 0 --show-failures
done
