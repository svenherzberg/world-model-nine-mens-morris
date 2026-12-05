#!/usr/bin/env bash
# Does a lookahead of three turns make the model play better?
#
# World model from random games; critic from random + clean teacher
# games (random only in the opening). Lookahead 1, 2 and 3, each in
# 100 games against the engine at depth 1 and 2, colours alternating.
# Side question: a critic from teacher games only, at lookahead 2.
# Decision rule (set before measuring): 3 is worth it if it scores at
# least 10 points more than 2 against depth 2, at under 2 s per move.
# Results: developer-notes/ (lookahead note)
set -euo pipefail

python -m morris_world_model generate
python -m morris_world_model train
python -m morris_world_model teacher
python -m morris_world_model train-critic \
  --data data/transitions.npz data/teacher.npz \
  --critic checkpoints/critic_mix.pt
python -m morris_world_model train-critic \
  --data data/teacher.npz --critic checkpoints/critic_teacher.pt

for lookahead in 1 2 3; do
  for depth in 1 2; do
    echo "=== critic mix, lookahead ${lookahead}, engine depth ${depth} ==="
    python -m morris_world_model match --critic checkpoints/critic_mix.pt \
      --lookahead "${lookahead}" --opponent alphabeta --depth "${depth}" \
      --games 100
  done
done

for depth in 1 2; do
  echo "=== critic teacher only, lookahead 2, engine depth ${depth} ==="
  python -m morris_world_model match --critic checkpoints/critic_teacher.pt \
    --lookahead 2 --opponent alphabeta --depth "${depth}" --games 100
done
