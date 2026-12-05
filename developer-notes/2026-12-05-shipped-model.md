# The shipped model: what it is and how it plays

**Context:** the model only has to *play* live, not be trained live.
So the trained networks now ship with the package
(`src/morris_world_model/pretrained/`, `38187ce`), and `play`,
`match`, `plan` and `latent` use them when there is no own checkpoint
(`7134340`). The talk demo runs without training by default
(`3f75fe8`).

## What ships

Trained by `experiments/final_model.sh` (run `47516637403`) with the
settings chosen in the [lookahead note](2026-12-05-lookahead.md):
world model from 1,000 random games, critic from those plus 5,000
clean teacher games, lookahead 2 when playing. Data, checksums and
sizes are in the README next to the files (1.4 MB together).

CPU training was not bit-for-bit reproducible between two runs with
the same seeds (successor accuracy 98.4% vs. 98.5%, critic loss
0.4705 vs. 0.4704). The shipped networks are therefore measured
separately.

## Measured strength of the shipped networks

`experiments/pretrained_check.sh`, run `47519663112`, nothing trained:

| Opponent           | Games | Wins | Draws | Losses | Points |
|--------------------|------:|-----:|------:|-------:|-------:|
| Random moves       | 50    | 38   | 12    | 0      | 88%    |
| Alpha-beta depth 1 | 100   | 15   | 57    | 28     | 44%    |
| Alpha-beta depth 2 | 100   | 1    | 35    | 64     | 18%    |

Goal puzzles, three actions deep: 95 of 100 solved (all 5 failures
model errors). Move time 0.01 s on average, 0.11 s at most.

## Interpretation

* **Consistent with the measurement it was chosen by** (46% and 22%
  there): within the noise of 100 games.
* **New: 12 draws against random moves.** Before the repetition rule
  (`89fda69`), the model won every game against random moves. Now it
  sometimes repeats a position three times instead of finishing the
  game. Its search values a won position the same whether the win is
  near or far, and it does not know about repetition, so when it is
  ahead it can shuffle stones as happily as the engine did.

## Next steps

* Let the model's search know the repetition rule, as a referee fact
  like "game over": a repeated position is a draw, worth ½. Then the
  model avoids repetitions when it is ahead (critic above ½) and seeks
  them when behind. Needs the game history in the player.
* Prefer nearer wins inside the lookahead, as the engine does.
