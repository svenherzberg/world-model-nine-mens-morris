# What the latent space knows, and why PCA does not show it

> **Later (6 December):** an untrained model of the same shape keeps
> much less (control), and t-SNE does show the structure: the trained
> model arranges its space by material. See
> [Checks before the talk](2026-12-06-talk-checks.md#1-the-latent-space-learned-but-not-more-than-the-board-shows).

**Context:** the talk promises a look at "what the latent space looks
like for winning versus losing positions". `python -m
morris_world_model latent` (`cf404b4`, `e82cfb1`) encodes 5,000
positions from 200 new games (seed 1, the model was trained on seed 0)
with the target encoder and analyses them. Numbers from the CI run of
`cf404b4` and from `experiments/talk_assets.sh`; both identical.
Figure: [docs/figures/latent_space.png](../docs/figures/latent_space.png).

## Observation

Linear probes, trained on 80% of the games and tested on the other 20%:

| Property read off the vectors    | Chance | Raw input | Latents |
|----------------------------------|-------:|----------:|--------:|
| Game phase (placing/moving/flying)| 83.7% | 92.3%     | 90.4%   |
| Material balance (R²)            | –      | 1.000     | 0.986   |
| Eventual winner (decided games)  | 50.8%  | 86.1%     | 86.7%   |

PCA: the first two components explain 16% and 12% of the latent
variance (raw input: 5% and 3%).

**The PCA panels show no visible structure.** Phase, material and
outcome are mixed in one round cloud, although the probes read all
three almost perfectly. Projected onto the direction a linear
regression learned to separate White's wins from Black's (fitted on
training games, plotted for unseen games), the two groups separate
clearly (fourth panel).

## Interpretation

* **The information is there, but spread out.** The latents keep game
  phase, material and who is ahead, readable with a linear function.
  It is just not concentrated in the two directions of largest
  variance, so PCA is the wrong lens to show it.
* **The model compresses.** Two components carry 28% of the latent
  variance versus 8% of the raw input: the 64 latent dimensions are
  much less spread out than the 76 input numbers.
* **Careful with "it knows who wins".** In random play, whoever has
  more pieces usually wins, so the outcome is mostly material. The
  latents predict the winner as well as the raw input does (86.7% vs.
  86.1%), not better. The model keeps what matters for the dynamics;
  it has not learned strategy, and was never asked to.
* Material is slightly lossy (R² 0.986 instead of 1.000): the latent
  space keeps it approximately, not exactly.

## Consequence

The figure has four panels (`e82cfb1`): three PCA views, honestly
showing the unstructured cloud, and the "who wins" direction, which
does show the separation. For the talk: show the fourth panel with the
probe table, and use the PCA cloud as "the naive look shows nothing".

## Open questions

* Control: the same probes on an untrained, randomly initialised
  encoder. Random projections also keep a lot of linear information;
  how much of the table is learned?
* Other properties: number of open mills, mobility, pieces in hand.
* A non-linear 2D view (t-SNE, UMAP) instead of PCA.
