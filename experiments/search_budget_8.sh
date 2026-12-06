#!/usr/bin/env bash
# The same as search_budget.sh at 8 moves, where Sonnet solves 92% in
# 16 s and the world model 84% at beam 1,024: wider beams only.
# Results: developer-notes/ (search budget note)
set -euo pipefail

for beam in 4096 16384 65536; do
  python -m morris_world_model plan --puzzles 50 --horizon 8 \
    --beam-width "${beam}" --show 0
done
