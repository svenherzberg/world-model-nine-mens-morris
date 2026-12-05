# Pretrained networks (branch `stronger-player`)

Used by `plan`, `latent`, `match` and `play` when there is no own
checkpoint in `checkpoints/`, so the model can play right after
installing. On this branch these are the stronger networks; `main`
still ships the first ones.

| File             | What it is                                   | Size    |
|------------------|----------------------------------------------|---------|
| `world_model.pt` | JEPA world model: encoder, EMA target encoder, predictor | 1.4 MB |
| `critic.pt`      | critic: latent → White's expected score (draw = 1/2) | 19 KB |

## How they were made

`experiments/candidate.sh`, GitHub Actions run `47536849519`
(commit `48943b7`), CPU:

* **World model:** 1,000 random games (seed 0) plus 5,000 teacher
  games (alpha-beta depth 2 against itself, four random opening
  actions per side), 20 epochs, 5-step rollouts; successor accuracy
  100%.
* **Critic:** outcomes of the same games, draws counting as 1/2 for
  each side; winner accuracy on held-out decided games 78.9%.

SHA-256:

```
8be20448685eca960775f886ba290caa9e4a4b9b989ba0326884693121847b8c  world_model.pt
56fdb2364ce9cbb5a7aab432e069605497623ddde16b7258777130dfec94a64a  critic.pt
```

## Strength

Against alpha-beta depth 2, 200 games, lookahead 2: 26% of the
points without quiescence, 29% with `--quiescence 2` (run
`47536849519`). The full measurement is in the developer note
`2026-12-05-stronger-player.md`.

Training on a CPU is not bit-for-bit reproducible across runs, so
`experiments/candidate.sh` gives equivalent, not identical networks.
