#!/usr/bin/env bash
# Learning from experience: a few rounds of sparring games, after each
# the critic is retrained on everything played so far.
#
# Round 0 is the critic from random + teacher games alone. Each round
# the model (lookahead 2) plays 500 games against alpha-beta depth 1,
# 1,000 against depth 2 and 500 against itself, a few random moves at
# the start. Measured after every round against depth 2 (200 games)
# and, as an opponent it never sparred with, depth 3 (50 games).
# The final networks are printed base64-encoded, as in final_model.sh.
# Results: developer-notes/ (stronger player note)
set -euo pipefail
source experiments/games.sh
ensure_games

ROUNDS=3
WORLD_FLAGS=""  # empty: the shipped world model
CRITIC_FLAGS="--draws"  # the variants measured alike; draws fit the search
BASE="data/transitions.npz data/teacher.npz"

mkdir -p checkpoints results
if [ -n "${WORLD_FLAGS}" ]; then
  # shellcheck disable=SC2086
  python -m morris_world_model train --data ${BASE} ${WORLD_FLAGS}
else
  cp src/morris_world_model/pretrained/world_model.pt checkpoints/
fi

train_critic() {
  # shellcheck disable=SC2086,SC2046
  python -m morris_world_model train-critic \
    --data ${BASE} $(ls data/sparring_*.npz 2>/dev/null) ${CRITIC_FLAGS}
}

measure() {
  echo "== round $1: measurement =="
  python -m morris_world_model match --opponent alphabeta --depth 2 \
    --games 200 --seed 7
  python -m morris_world_model match --opponent alphabeta --depth 3 \
    --games 50 --seed 7
}

train_critic
measure 0
for round in $(seq 1 "${ROUNDS}"); do
  echo "== round ${round}: sparring =="
  python -m morris_world_model sparring --opponent alphabeta --depth 1 \
    --games 500 --seed "${round}" --out "data/sparring_${round}_d1.npz"
  python -m morris_world_model sparring --opponent alphabeta --depth 2 \
    --games 1000 --seed "${round}" --out "data/sparring_${round}_d2.npz"
  python -m morris_world_model sparring --opponent model \
    --games 500 --seed "${round}" --out "data/sparring_${round}_self.npz"
  train_critic
  measure "${round}"
done

cp checkpoints/world_model.pt checkpoints/critic.pt results/
for file in results/world_model.pt results/critic.pt; do
  sha256sum "${file}"
  echo "BEGIN-BASE64 ${file}"
  base64 -w 0 "${file}"
  echo
  echo "END-BASE64 ${file}"
done
