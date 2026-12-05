#!/usr/bin/env bash
# Train the networks that ship with the package (pretrained/).
#
# Same settings and seeds as lookahead_ladder.sh: world model from
# 1,000 random games, critic from random + 5,000 clean teacher games.
# CPU training is not bit-for-bit reproducible across runs, so this is
# an equivalent model, not the identical one; experiments/
# pretrained_check.sh measures the shipped networks. The two files
# are printed base64-encoded between BEGIN/END markers so they can be
# copied out of the job log; they are also uploaded as artifacts.
set -euo pipefail

python -m morris_world_model generate
python -m morris_world_model train
python -m morris_world_model teacher
python -m morris_world_model train-critic \
  --data data/transitions.npz data/teacher.npz

mkdir -p results
cp checkpoints/world_model.pt checkpoints/critic.pt results/
for file in results/world_model.pt results/critic.pt; do
  sha256sum "${file}"
  echo "BEGIN-BASE64 ${file}"
  base64 -w 0 "${file}"
  echo
  echo "END-BASE64 ${file}"
done
