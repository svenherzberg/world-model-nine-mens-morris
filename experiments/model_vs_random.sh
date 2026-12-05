#!/usr/bin/env bash
# How strong is the world model as a player? Step 1 of playing to win.
#
# Trains world model and critic with the default settings, then plays
# 100 games against random moves (colours alternating), once with the
# full lookahead (own turn + reply) and once with the critic alone
# (own turn only), to see what the lookahead adds.
# Results: developer-notes/ (playing-to-win results)
set -euo pipefail

python -m morris_world_model generate
python -m morris_world_model train
python -m morris_world_model train-critic

echo "=== lookahead 2: own turn and the opponent's reply ==="
python -m morris_world_model match --games 100 --lookahead 2
echo "=== lookahead 1: own turn only ==="
python -m morris_world_model match --games 100 --lookahead 1
