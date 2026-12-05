#!/usr/bin/env bash
# Does learning from teacher games make the model play better?
#
# The ladder: 50 games each against random moves and the alpha-beta
# engine at depth 1, 2 and 3 (colours alternating). Measured three
# times:
#   A  world model and critic learned from random games only
#   B  same world model, critic learned from random + teacher games
#   C  world model and critic both learned from random + teacher games
# Results: developer-notes/ (teacher and ladder note)
set -euo pipefail

ladder() {
  local checkpoint="$1" critic="$2"
  python -m morris_world_model match --checkpoint "${checkpoint}" \
    --critic "${critic}" --opponent random --games 50
  for depth in 1 2 3; do
    python -m morris_world_model match --checkpoint "${checkpoint}" \
      --critic "${critic}" --opponent alphabeta --depth "${depth}" --games 50
  done
}

python -m morris_world_model generate
python -m morris_world_model train
python -m morris_world_model train-critic
echo "=== A: random games only ==="
ladder checkpoints/world_model.pt checkpoints/critic.pt

python -m morris_world_model teacher
python -m morris_world_model train-critic \
  --data data/transitions.npz data/teacher.npz \
  --critic checkpoints/critic_teacher.pt
echo "=== B: critic also learned from teacher games ==="
ladder checkpoints/world_model.pt checkpoints/critic_teacher.pt

python -m morris_world_model train \
  --data data/transitions.npz data/teacher.npz \
  --checkpoint checkpoints/world_model_teacher.pt
python -m morris_world_model train-critic \
  --checkpoint checkpoints/world_model_teacher.pt \
  --data data/transitions.npz data/teacher.npz \
  --critic checkpoints/critic_both.pt
echo "=== C: world model and critic learned from teacher games ==="
ladder checkpoints/world_model_teacher.pt checkpoints/critic_both.pt
