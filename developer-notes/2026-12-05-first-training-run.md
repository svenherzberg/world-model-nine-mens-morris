# First training run: accuracy peaks, then drops

**Context:** first full run on GitHub Actions (CPU), commit `639e7fc`,
default settings: 1,000 random games, 135,593 training and 15,842
validation transitions, 20 epochs, no variance term.

## Observation

| Epoch | Val loss | Latent std | Successor acc |
|------:|---------:|-----------:|--------------:|
| 1     | 0.0051   | 0.189      | 72.2%         |
| 5     | 0.0009   | 0.145      | 79.7%         |
| 10    | 0.0006   | 0.141      | 91.4%         |
| 11    | 0.0005   | 0.144      | 92.9%         |
| 14    | 0.0006   | 0.161      | **93.5%**     |
| 17    | 0.0007   | 0.184      | 92.5%         |
| 20    | 0.0009   | 0.215      | 89.0%         |

* **No collapse.** The latent spread never fell below 0.138. The EMA
  target encoder alone was enough; the optional variance term was not
  needed.
* **Learning works.** After one epoch the model already picks the
  right successor among all legal moves in 72% of cases, at epoch 14
  in 93.5%.
* **Then it gets worse.** From epoch 9 on, the latent spread keeps
  growing (0.138 to 0.215). From epoch 11 on, the validation loss
  rises again (0.0005 to 0.0009) and the successor accuracy drops
  (93.5% to 89.0%).
* **Reproducible.** Two later CI runs (`3885ec7`, `deac701`) printed
  exactly the same numbers. Seeds are fixed everywhere.

## Interpretation

The training loss rises together with the validation loss, so this is
not classic overfitting. More likely the encoder and its EMA copy keep
drifting apart while the latents spread out, and the fixed learning
rate is too high for the late phase. This is a hypothesis, not tested
yet.

## Consequence

Training now keeps the epoch with the best successor accuracy instead
of the last one (`3885ec7`). In the rerun that is epoch 14 with 93.5%.

Caveat: the same 200 validation positions select the best epoch and
report its accuracy, so 93.5% is slightly optimistic.

## Open questions

* Does a decaying learning rate (e.g. cosine) remove the late drop?
* Does a higher EMA decay (0.995, 0.999) slow the drift?
* How does accuracy depend on the game phase (placing, moving,
  flying)?
