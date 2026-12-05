#!/usr/bin/env bash
# How long does the model need per move with a lookahead of 1, 2, 3?
#
# A quick timing test before the real measurement: a few games against
# the engine at depth 2. The critic's quality does not matter here, so
# it learns from random games only.
# Results: developer-notes/ (lookahead note)
set -euo pipefail

python -m morris_world_model generate
python -m morris_world_model train
python -m morris_world_model train-critic

for lookahead in 1 2 3; do
  echo "=== lookahead ${lookahead} ==="
  python -m morris_world_model match --lookahead "${lookahead}" \
    --opponent alphabeta --depth 2 --games 6
done
