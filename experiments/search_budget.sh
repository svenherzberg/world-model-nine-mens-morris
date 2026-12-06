#!/usr/bin/env bash
# What does the world model reach with the LLM's time? Sonnet needs
# about 40 s per 12-move puzzle (96%); the world model used 0.7 s at
# beam 1,024 (52%), and 18 of its 24 failures were search errors. The
# same 50 puzzles at 12 moves with beams from 64 to 65,536, each
# reporting success, time per puzzle and how much of the beam held
# positions it already had.
# Results: developer-notes/ (search budget note)
set -euo pipefail

for beam in 64 256 1024 4096 16384 65536; do
  python -m morris_world_model plan --puzzles 50 --horizon 12 \
    --beam-width "${beam}" --show 0
done
