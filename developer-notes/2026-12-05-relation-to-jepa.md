# How this model relates to JEPA

**Context:** the talk proposal says "based on Meta's Joint Embedding
Predictive Architecture (JEPA)". This note pins down what exactly we
take from JEPA, where we differ from Meta's published models, and why.

## JEPA in one paragraph

JEPA goes back to Yann LeCun's position paper *A Path Towards
Autonomous Machine Intelligence* (2022). An encoder embeds one view of
the data, and a predictor has to predict the embedding of another view.
The prediction happens in representation space: nothing is ever
reconstructed (no pixels, no board). The catch is collapse: if every
input maps to the same embedding, prediction becomes trivial. JEPAs
prevent this, for example with a target encoder that is a slowly
moving average (EMA) of the encoder and gets no gradients.

## What we use: JEPA concepts in the code

| JEPA concept                     | In this project                                    |
|----------------------------------|----------------------------------------------------|
| Context encoder                  | `StateEncoder`, `model.encoder`                    |
| Target encoder (EMA, no gradient)| `model.target_encoder`, `update_target_encoder()` |
| Predictor                        | `Predictor`, conditioned on the move               |
| Loss in representation space     | `prediction_loss()`, squared L2                    |
| Collapse prevention              | EMA target encoder; optional VICReg variance term  |
| Energy used for planning         | latent distance to the goal (`planning.py`)        |

## The JEPA family compared

| Model           | Predicts                                  | Actions | Encoder                        | Planning                         |
|-----------------|-------------------------------------------|---------|--------------------------------|----------------------------------|
| I-JEPA (2023)   | masked image regions                      | no      | trained                        | no                               |
| V-JEPA (2024)   | masked video regions                      | no      | trained                        | no                               |
| V-JEPA 2-AC (2025) | future video frames, given robot actions | yes  | V-JEPA 2, pretrained, frozen   | robot arm, image as goal         |
| PLDM, EB-JEPA   | future observations, given actions        | yes     | trained jointly with predictor | yes                              |
| **This project**| next board position, given a move         | yes     | trained jointly, from scratch  | beam search, position as goal    |

I-JEPA and V-JEPA learn representations; they have no actions and
cannot plan. The members with actions are world models (often called
JEPA-WMs). This project belongs to that second group.

## Differences in detail, and why

1. **No masking, but time.** We do not hide parts of a position.
   Context is the position before a move, target the position after it.
   That is the world-model use of JEPA, as in V-JEPA 2-AC.
2. **Encoder trained jointly, not frozen.** V-JEPA 2-AC builds on an
   encoder pretrained on over a million hours of video and then frozen.
   No such encoder exists for board positions, and our state is tiny
   (76 numbers), so encoder and predictor are trained together from
   scratch, like PLDM and EB-JEPA. The EMA target encoder was enough to
   prevent collapse ([first training run](2026-12-05-first-training-run.md)).
3. **Discrete moves, including the player.** Robot actions are
   continuous vectors. Our moves are discrete ids with a learned
   embedding, and the player is part of the move
   ([horizon-2 failures](2026-12-05-horizon-2-failures.md)).
4. **Multi-step rollouts in training.** A reproduction of Meta's
   V-JEPA 2-AC training combines a teacher-forcing loss with a two-step
   autoregressive rollout. We arrived at the same idea independently:
   our predictor imagines three moves ahead during training
   ([multi-step training](2026-12-05-multi-step-training.md)). Meta
   uses an L1 loss, we use squared L2.
5. **Planning by search, not optimisation.** V-JEPA 2-AC optimises
   continuous action sequences towards an image goal. Board moves are
   discrete and few, so we run a beam search over legal moves and rank
   by latent distance to the goal position.
6. **Scale.** Small MLPs on 76 numbers instead of large vision
   transformers on video. The ideas are the same; everything fits on a
   laptop CPU.

## How to say it in the talk

"An action-conditioned JEPA world model in the style of V-JEPA 2-AC,
with encoder and predictor trained jointly from scratch."

## Sources

* Y. LeCun: *A Path Towards Autonomous Machine Intelligence*, 2022.
* M. Assran et al.: *Self-Supervised Learning from Images with a
  Joint-Embedding Predictive Architecture* (I-JEPA), 2023.
* A. Bardes et al.: *Revisiting Feature Prediction for Learning Visual
  Representations from Video* (V-JEPA), 2024.
* M. Assran et al.: *V-JEPA 2: Self-Supervised Video Models Enable
  Understanding, Prediction and Planning*, 2025.
  <https://arxiv.org/abs/2506.09985>
* *What Drives Success in Physical Planning with Joint-Embedding
  Predictive World Models?* (overview of JEPA world models including
  PLDM and EB-JEPA). <https://arxiv.org/abs/2512.24497>
* Training losses of V-JEPA 2-AC as described by an independent
  reproduction: <https://huggingface.co/dobri420/vjepa2-cac>
