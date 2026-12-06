#!/usr/bin/env bash
# Does a small, fast LLM plan as well? Claude Haiku 5.5 on the same
# puzzles as Sonnet (1-3 moves: 100 each; 4 and 8 moves: 50 each),
# and both models plus the world model on 12 moves (50 puzzles), to see
# where planning in text breaks down. Up to 16,000 output tokens, so
# answers are not cut off.
# Results: developer-notes/ (LLM baseline results note)
# The API credit ran out after Haiku's 1-3 moves; the rest was rerun
# with llm_haiku_long.sh and llm_sonnet_12.sh.
set -euo pipefail
LONG="--max-tokens 16000"

for beam in 64 1024; do
  python -m morris_world_model plan --puzzles 50 --horizon 12 \
    --beam-width "${beam}" --show 0
done
# shellcheck disable=SC2086
python -m morris_world_model llm --model claude-haiku-5-5 --horizons 1 2 3 \
  --puzzles 100 ${LONG} --show 1 --answers results/haiku_short.jsonl
# shellcheck disable=SC2086
python -m morris_world_model llm --model claude-haiku-5-5 \
  --horizons 4 8 12 --puzzles 50 ${LONG} --show 1 \
  --answers results/haiku_long.jsonl
# shellcheck disable=SC2086
python -m morris_world_model llm --horizons 12 --puzzles 50 ${LONG} \
  --show 1 --answers results/sonnet_12.jsonl
