#!/usr/bin/env bash
# Against alpha-beta depth 3, main's networks (45%) beat this branch's
# (24%), although the branch's are much stronger against depth 1 and
# 2. Networks or quiescence? Both networks with and without
# quiescence, 100 games each, same seeds as the checks.
# Results: developer-notes/ (stronger player note)
set -euo pipefail
git fetch -q --depth 1 origin main
mkdir -p checkpoints/main checkpoints/branch
for net in world_model critic; do
  git show "origin/main:src/morris_world_model/pretrained/${net}.pt" \
    > "checkpoints/main/${net}.pt"
  cp "src/morris_world_model/pretrained/${net}.pt" checkpoints/branch/
done
for nets in main branch; do
  for quiescence in 0 2; do
    echo "== ${nets} networks, quiescence ${quiescence} =="
    python -m morris_world_model match --opponent alphabeta --depth 3 \
      --games 100 --lookahead 2 --quiescence "${quiescence}" \
      --checkpoint "checkpoints/${nets}/world_model.pt" \
      --critic "checkpoints/${nets}/critic.pt"
  done
done
