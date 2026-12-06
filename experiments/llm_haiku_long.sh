#!/usr/bin/env bash
# The Haiku part of llm_small.sh that the API credit cut off: Claude
# Haiku 5.5 on 4, 8 and 12 moves (50 puzzles each, same seed, so the
# same puzzles as Sonnet and the world model). Up to 16,000 output
# tokens, so answers are not cut off.
# Results: developer-notes/ (talk checks note)
set -euo pipefail

python -m morris_world_model llm --model claude-haiku-5-5 \
  --horizons 4 8 12 --puzzles 50 --max-tokens 16000 --show 1 \
  --answers results/haiku_long.jsonl
