#!/usr/bin/env bash
# Control for the latent-space claim: the same probes on the trained
# world model and on a randomly initialised one of the same shape.
# What the untrained model shows too was not learned.
# Results: developer-notes/ (talk checks note)
set -euo pipefail
python -m morris_world_model latent --no-figure
python -m morris_world_model latent --no-figure --untrained
