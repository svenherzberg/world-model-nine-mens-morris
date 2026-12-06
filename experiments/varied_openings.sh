#!/usr/bin/env bash
# Are the player comparisons robust? The networks of first-player
# (lookahead 2) and of today (lookahead 2, quiescence 2) against
# alpha-beta depth 1, 2 and 3, without and with two random opening
# actions per side. Every match reports how many distinct games it
# held. Same openings for both players.
# Results: developer-notes/ (talk checks note)
set -euo pipefail
FIRST=73c4e0bb7e8f3c14ca4e324e7640f28008c29763  # tag first-player
git fetch -q --depth 1 origin "${FIRST}"
mkdir -p checkpoints/first
for net in world_model critic; do
  git show "FETCH_HEAD:src/morris_world_model/pretrained/${net}.pt" \
    > "checkpoints/first/${net}.pt"
done

match() {
  python -m morris_world_model match --opponent alphabeta "$@"
}

for openings in 0 2; do
  for depth in 1 2 3; do
    games=$([ "${depth}" = 2 ] && echo 200 || echo 100)
    echo "== first-player, depth ${depth}, opening moves ${openings} =="
    match --depth "${depth}" --games "${games}" \
      --opening-moves "${openings}" --quiescence 0 \
      --checkpoint checkpoints/first/world_model.pt \
      --critic checkpoints/first/critic.pt
    echo "== today, depth ${depth}, opening moves ${openings} =="
    match --depth "${depth}" --games "${games}" \
      --opening-moves "${openings}"
  done
done
