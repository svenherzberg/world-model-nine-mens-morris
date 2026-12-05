#!/usr/bin/env bash
# Checks that the API key and the LLM pipeline work: three one-move
# puzzles, a few cents. Not a result; the real run is llm_baseline.sh.
set -euo pipefail

python -m morris_world_model llm --horizons 1 --puzzles 3 --show 3
