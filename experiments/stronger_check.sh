#!/usr/bin/env bash
# Measure the networks shipped on this branch, as pretrained_check.sh
# does for main, with the settings of the stronger player: lookahead
# 2, quiescence 2. Depth 3 was never a sparring partner or used to
# choose settings: an unseen opponent.
# Results: developer-notes/ (stronger player note)
set -euo pipefail
PLAYER="--lookahead 2 --quiescence 2"

# shellcheck disable=SC2086
python -m morris_world_model match ${PLAYER} --opponent random --games 50
for depth in 1 2 3; do
  games=$([ "${depth}" = 2 ] && echo 200 || echo 100)
  # shellcheck disable=SC2086
  python -m morris_world_model match ${PLAYER} --opponent alphabeta \
    --depth "${depth}" --games "${games}"
done
python -m morris_world_model plan --puzzles 100 --horizon 3 --show 0
