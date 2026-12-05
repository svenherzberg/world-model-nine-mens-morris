#!/usr/bin/env bash
# The candidate for the strongest player, trained from scratch: world
# model on random + teacher games (5 rollout steps), critic with draws
# as 1/2. Measured against alpha-beta depth 2 (200 games, lookahead 2)
# without and with quiescence. The networks are printed base64-encoded
# so they can be taken from the log, as in final_model.sh.
# Results: developer-notes/ (stronger player note)
set -euo pipefail
source experiments/games.sh
ensure_games
DATA="data/transitions.npz data/teacher.npz"

# shellcheck disable=SC2086
python -m morris_world_model train --data ${DATA} --rollout-steps 5
# shellcheck disable=SC2086
python -m morris_world_model train-critic --data ${DATA} --draws

mkdir -p results
cp checkpoints/world_model.pt checkpoints/critic.pt results/
for file in results/world_model.pt results/critic.pt; do
  sha256sum "${file}"
  echo "BEGIN-BASE64 ${file}"
  base64 -w 0 "${file}"
  echo
  echo "END-BASE64 ${file}"
done

for quiescence in 0 2; do
  python -m morris_world_model match --opponent alphabeta --depth 2 \
    --games 200 --quiescence "${quiescence}"
done
