#!/usr/bin/env bash
# Single-step vs. multi-step training, measured by planning success.
#
# Trains one model with 1-step and one with 3-step rollouts on the same
# data, then lets each solve 100 puzzles per horizon (1, 2 and 3 moves).
# Results: developer-notes/2026-12-05-multi-step-training.md
set -euo pipefail

python -m morris_world_model generate

for steps in 1 3; do
  checkpoint="checkpoints/rollout_${steps}.pt"
  echo "=== training with ${steps}-step rollouts ==="
  python -m morris_world_model train \
    --rollout-steps "${steps}" --checkpoint "${checkpoint}"
  for horizon in 1 2 3; do
    echo "=== ${steps}-step model, horizon ${horizon} ==="
    python -m morris_world_model plan --checkpoint "${checkpoint}" \
      --horizon "${horizon}" --puzzles 100 --show 0
  done
done
