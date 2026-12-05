#!/usr/bin/env bash
# Assets for the talk: the demo recording and the latent-space figure.
#
# The files end up in docs/ and are uploaded as workflow artifacts.
# They are also printed base64-encoded between BEGIN/END markers, so
# they can be copied out of the job log in environments that cannot
# reach artifact downloads.
set -euo pipefail

python demo/talk_demo.py --record docs/recordings/demo.cast
python -m morris_world_model latent --figure docs/figures/latent_space.png

for file in docs/recordings/demo.cast docs/recordings/demo.txt \
            docs/figures/latent_space.png; do
  echo "BEGIN-BASE64 ${file}"
  base64 -w 0 "${file}"
  echo
  echo "END-BASE64 ${file}"
done
