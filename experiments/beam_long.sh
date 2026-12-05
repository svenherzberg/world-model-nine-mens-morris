#!/usr/bin/env bash
# On longer puzzles, half the world model's failures were search
# errors: the beam search (64 wide) dropped the right sequence. A wider
# beam costs only time. The same 50 puzzles as llm_long.sh.
# Results: developer-notes/ (LLM baseline results note)
set -euo pipefail

for horizon in 6 8; do
  for beam in 256 1024; do
    echo "== horizon ${horizon}, beam width ${beam} =="
    python -m morris_world_model plan --puzzles 50 --horizon "${horizon}" \
      --beam-width "${beam}" --show 0
  done
done
