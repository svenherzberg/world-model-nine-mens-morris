# Pretrained networks

Used by `plan`, `latent`, `match` and `play` when there is no own
checkpoint in `checkpoints/`, so the model can play right after
installing.

| File             | What it is                                   | Size    |
|------------------|----------------------------------------------|---------|
| `world_model.pt` | JEPA world model: encoder, EMA target encoder, predictor | 1.4 MB |
| `critic.pt`      | critic: latent → probability that White wins | 19 KB   |

## How they were made

`experiments/final_model.sh`, GitHub Actions run `47516637403`
(commit `aadb7ea`), CPU:

* **World model:** 1,000 random games (seed 0), 20 epochs, 3-step
  rollouts; best epoch 20, successor accuracy 98.5%.
* **Critic:** outcomes of the same random games plus 5,000 clean
  teacher games (alpha-beta depth 2, four random opening actions per
  side; 3,470 decided); winner accuracy on held-out games 76.0%.

SHA-256:

```
df384b6ddf39be7fd41a5e4caa6895cb93dc9744679cc830c1cbd2fcd27a3993  world_model.pt
2406d22aabb0c95d6fb4213ecd3f967fd17b033bc655b27b204dd4d3a85839d6  critic.pt
```

## Strength

Measured with these settings in `experiments/lookahead_ladder.sh`
(lookahead 2, 100 games each): 46% of the points against the
alpha-beta engine at depth 1, 22% against depth 2. Training on a CPU
is not bit-for-bit reproducible across runs (that run reported 98.4%
successor accuracy, this one 98.5%), so these networks are a fresh
training with the same settings, not the identical ones.

To train your own: see the README in the repository root.
