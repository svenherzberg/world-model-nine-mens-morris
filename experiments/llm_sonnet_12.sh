#!/usr/bin/env bash
# The Sonnet part of llm_small.sh that the API credit cut off: Claude
# Sonnet 5.5 on 12 moves (50 puzzles, same seed, so the same puzzles as
# Haiku and the world model). Does planning in text break down where
# the world model does (30-52 %)? Up to 16,000 output tokens.
# Results: developer-notes/ (talk checks note)
set -euo pipefail

python -m morris_world_model llm --horizons 12 --puzzles 50 \
  --max-tokens 16000 --show 1 --answers results/sonnet_12.jsonl
