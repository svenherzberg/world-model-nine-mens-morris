#!/usr/bin/env bash
# Where does the model player lose strength: imagination or judgement?
#
# The shipped networks against alpha-beta depth 2, 200 games each:
# the normal player against the oracle, which judges the real
# positions instead of imagined ones, at lookahead 2 and 3. A short
# run at lookahead 4 for the move time.
# Results: developer-notes/ (stronger player note)
set -euo pipefail

vs_depth2() {
  python -m morris_world_model match --opponent alphabeta --depth 2 "$@"
}

vs_depth2 --games 200 --lookahead 2
vs_depth2 --games 200 --lookahead 2 --oracle-latents
vs_depth2 --games 200 --lookahead 3
vs_depth2 --games 200 --lookahead 3 --oracle-latents
vs_depth2 --games 40 --lookahead 4
