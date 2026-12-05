#!/usr/bin/env bash
# Measure the networks shipped in src/morris_world_model/pretrained/.
#
# Nothing is trained: without checkpoints/, the commands use the
# shipped networks. Lookahead 2, as in the browser game.
# Results: developer-notes/ (shipped model note)
set -euo pipefail

python -m morris_world_model match --opponent random --games 50
python -m morris_world_model match --opponent alphabeta --depth 1 --games 100
python -m morris_world_model match --opponent alphabeta --depth 2 --games 100
python -m morris_world_model plan --puzzles 100 --horizon 3 --show 0
