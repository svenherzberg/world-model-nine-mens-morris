#!/usr/bin/env bash
# t-SNE maps of the latent space: raw board features, the trained world
# model and an untrained one of the same shape, on the same 5,000
# positions from new random games. The figure is printed base64-encoded
# so it can be taken from the log.
# Results: developer-notes/ (talk checks note)
set -euo pipefail
source experiments/lib.sh
python -m morris_world_model latent --no-figure \
  --tsne docs/figures/latent_tsne.png
print_files docs/figures/latent_tsne.png
