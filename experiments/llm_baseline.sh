#!/usr/bin/env bash
# The world model's planning puzzles, solved by an LLM without tools.
#
# Same seed and settings as the planning experiments, so the LLM gets
# exactly the 100 puzzles per horizon the world model solved.
# Needs the repository secret ANTHROPIC_API_KEY.
# Results: developer-notes/ (LLM baseline note)
set -euo pipefail

python -m morris_world_model llm --horizons 1 2 3 --puzzles 100 --show 2
