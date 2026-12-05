#!/usr/bin/env bash
# Where does planning in text break down? Longer puzzles: 4, 6 and 8
# actions between start and goal, 50 each, for the world model and the
# LLM (same puzzles: same seed). The LLM may write up to 16,000 tokens,
# so that answers are not cut off. Both report time per puzzle; the
# LLM also its tokens.
# Results: developer-notes/ (LLM baseline results note)
set -euo pipefail
HORIZONS="4 6 8"
PUZZLES=50

for horizon in ${HORIZONS}; do
  python -m morris_world_model plan --puzzles "${PUZZLES}" \
    --horizon "${horizon}" --show 0
done
# shellcheck disable=SC2086
python -m morris_world_model llm --horizons ${HORIZONS} \
  --puzzles "${PUZZLES}" --max-tokens 16000 --show 1
