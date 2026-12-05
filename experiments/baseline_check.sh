#!/usr/bin/env bash
# The networks shipped on main, measured exactly like
# stronger_check.sh measures this branch's (same opponents, games and
# seeds), but as main plays: lookahead 2, no quiescence. The fair
# "before" for the "after".
# Results: developer-notes/ (stronger player note)
set -euo pipefail
mkdir -p checkpoints
git fetch -q --depth 1 origin main  # CI checks out this branch only
git show origin/main:src/morris_world_model/pretrained/world_model.pt \
  > checkpoints/world_model.pt
git show origin/main:src/morris_world_model/pretrained/critic.pt \
  > checkpoints/critic.pt
PLAYER="--lookahead 2"

# shellcheck disable=SC2086
python -m morris_world_model match ${PLAYER} --opponent random --games 50
for depth in 1 2 3; do
  games=$([ "${depth}" = 2 ] && echo 200 || echo 100)
  # shellcheck disable=SC2086
  python -m morris_world_model match ${PLAYER} --opponent alphabeta \
    --depth "${depth}" --games "${games}"
done
python -m morris_world_model plan --puzzles 100 --horizon 3 --show 0
