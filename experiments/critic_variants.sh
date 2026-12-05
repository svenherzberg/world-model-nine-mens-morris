#!/usr/bin/env bash
# Which critic plays best? All on the shipped world model, trained on
# random + teacher games, each measured with 200 games against
# alpha-beta depth 2 at lookahead 2.
#
#   base      as shipped (decided games, real positions, 64 hidden)
#   draws     games without a winner count as 1/2
#   imagined  also positions imagined 1-4 actions ahead
#   both      draws + imagined
#   wide      both, 256 hidden units
# Results: developer-notes/ (stronger player note)
set -euo pipefail
source experiments/games.sh
ensure_games

mkdir -p checkpoints
cp src/morris_world_model/pretrained/world_model.pt checkpoints/

variant() {
  local name=$1
  shift
  echo "== critic variant: ${name} $* =="
  python -m morris_world_model train-critic \
    --data data/transitions.npz data/teacher.npz \
    --critic "checkpoints/critic_${name}.pt" "$@"
  python -m morris_world_model match --opponent alphabeta --depth 2 \
    --games 200 --critic "checkpoints/critic_${name}.pt"
}

variant base
variant draws --draws
variant imagined --imagined-steps 4
variant both --draws --imagined-steps 4
variant wide --draws --imagined-steps 4 --hidden-dim 256
