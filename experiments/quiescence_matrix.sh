#!/usr/bin/env bash
# This branch's networks with quiescence 0, 1 and 2 against alpha-beta
# depth 1, 2 and 3: the combinations not yet measured (same seeds as
# the checks). Quiescence helps against depth 1 and 2 but hurts
# against depth 3; the setting with the best average over all three
# depths is the one to play with.
# Results: developer-notes/ (stronger player note)
set -euo pipefail

measure() {
  echo "== quiescence $1, depth $2 =="
  python -m morris_world_model match --opponent alphabeta --depth "$2" \
    --games "$3" --lookahead 2 --quiescence "$1"
}

measure 0 1 100
measure 1 1 100
measure 1 2 200
measure 1 3 100
