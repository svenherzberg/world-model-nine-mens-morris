#!/usr/bin/env bash
# Does the world model imagine real play better when it also learns
# from teacher games, and does deeper rollout training help deeper
# search? Each world model gets a critic trained the same way
# (CRITIC_FLAGS) and is measured against alpha-beta depth 2 (200
# games, lookahead 2) and on 100 goal puzzles (horizon 3).
#
#   mixed3   random + teacher games, rollout training 3 steps
#   mixed5   random + teacher games, rollout training 5 steps
# Baseline: the shipped world model, see critic_variants.sh.
# Results: developer-notes/ (stronger player note)
set -euo pipefail
source experiments/games.sh
ensure_games
CRITIC_FLAGS=${CRITIC_FLAGS:---draws --imagined-steps 4}
DATA="data/transitions.npz data/teacher.npz"

variant() {
  local name=$1
  shift
  local model="checkpoints/world_${name}.pt"
  local critic="checkpoints/critic_${name}.pt"
  echo "== world model variant: ${name} $* =="
  # shellcheck disable=SC2086
  python -m morris_world_model train --data ${DATA} --checkpoint "${model}" "$@"
  # shellcheck disable=SC2086
  python -m morris_world_model train-critic --data ${DATA} \
    --checkpoint "${model}" --critic "${critic}" ${CRITIC_FLAGS}
  python -m morris_world_model match --opponent alphabeta --depth 2 \
    --games 200 --checkpoint "${model}" --critic "${critic}"
  python -m morris_world_model plan --puzzles 100 --horizon 3 --show 0 \
    --checkpoint "${model}"
}

variant mixed3 --rollout-steps 3
variant mixed5 --rollout-steps 5
