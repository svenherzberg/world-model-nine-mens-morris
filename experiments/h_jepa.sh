#!/usr/bin/env bash
# Where this goes: planning on two levels, in the spirit of H-JEPA.
# 1. Train a macro model on the frozen shipped world model: one jump
#    for four moves. Its log compares how far 12 imagined moves land
#    from the real position, as 12 single steps and as 3 jumps.
# 2. The 12- and 8-move puzzles (50 each, as for the LLM) with the
#    flat search and with subgoals, re-imagined segment ends, or both;
#    beam 1,024 and 64, merging copies at radius 0.05 throughout.
# Results: developer-notes/ (H-JEPA note)
set -euo pipefail
source experiments/lib.sh
ensure_games
DATA="data/transitions.npz data/teacher.npz"

# shellcheck disable=SC2086
python -m morris_world_model train-macro --data ${DATA}
mkdir -p results
cp checkpoints/macro.pt results/
print_files results/macro.pt

plan() {
  python -m morris_world_model plan --puzzles 50 --merge-radius 0.05 \
    --show 0 "$@"
}
for horizon in 12 8; do
  for beam in 1024 64; do
    plan --horizon "${horizon}" --beam-width "${beam}"
    for mode in subgoals reanchor both; do
      plan --horizon "${horizon}" --beam-width "${beam}" \
        --macro checkpoints/macro.pt --hierarchy "${mode}"
    done
  done
done
