#!/usr/bin/env bash
# Does looking further along mill-closing moves (quiescence) help?
# The shipped networks against alpha-beta depth 2, 200 games each.
# Results: developer-notes/ (stronger player note)
set -euo pipefail

vs_depth2() {
  python -m morris_world_model match --opponent alphabeta --depth 2 "$@"
}

vs_depth2 --games 200 --lookahead 2
vs_depth2 --games 200 --lookahead 2 --quiescence 2
vs_depth2 --games 200 --lookahead 2 --quiescence 4
vs_depth2 --games 200 --lookahead 1 --quiescence 2
vs_depth2 --games 100 --lookahead 4 --quiescence 2
