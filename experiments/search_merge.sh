#!/usr/bin/env bash
# Different move orders lead to the same position and fill the beam
# with copies. Does merging candidates the model imagines close
# together (--merge-radius, decided in latent space, not on the board)
# make room for better ones? 12 moves, 50 puzzles, beam 1,024 and
# 4,096, several radii; radius 0 is the plain search.
# Results: developer-notes/ (search budget note)
set -euo pipefail

for beam in 1024 4096; do
  for radius in 0.02 0.05 0.1 0.2 0.4; do
    python -m morris_world_model plan --puzzles 50 --horizon 12 \
      --beam-width "${beam}" --merge-radius "${radius}" --show 0
  done
done
