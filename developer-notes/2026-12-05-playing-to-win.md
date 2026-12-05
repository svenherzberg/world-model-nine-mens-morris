# Playing to win: what is missing, and how LeCun would add it

**Context:** with the browser game (`8f71a94`) the question came up
whether the model can play a complete game against a person. It
cannot yet; this note records why, the options, and how they relate to
LeCun's architecture. Decision on the approach: pending.

## What the model can and cannot do

The world model predicts where a move leads. The planner searches move
sequences towards a **given goal position**. Nothing in the system
says what a *good* position is, so it has no reason to prefer one move
over another in a real game. For now, the browser opponent plays
random legal moves.

Playing to win needs two things:

* an **evaluation**: how good is this position for me?
* a **search**: which move leads to the best position, assuming the
  opponent answers well?

The search exists. The evaluation is missing.

## How this maps to LeCun's architecture

LeCun's *A Path Towards Autonomous Machine Intelligence* (2022)
describes an agent made of modules. Planning with a world model,
model-predictive control, is its core, not reinforcement learning:

| LeCun's module | Role                                      | Here                          |
|----------------|-------------------------------------------|-------------------------------|
| Perception     | estimate the current state                | encoder                       |
| World model    | predict the result of actions             | predictor                     |
| Actor          | find the action sequence with lowest cost | beam search                   |
| Cost           | scalar "discomfort" of a state            | distance to the goal position |
| Critic         | trainable estimate of future cost         | **missing**                   |

LeCun does not reject evaluations; he rejects RL as the main way of
learning, because it needs too many trials. A critic learned from
observed outcomes, combined with planning in the world model, is
exactly his recipe.

## Options

1. **Critic from the latent space (proposed).** A small head learns
   from the self-play games which latents led to a win for White or
   Black: the "who wins" direction from the
   [latent-space note](2026-12-05-latent-space.md). To move, the model
   imagines every legal move and every reply and picks the move with
   the best worst case (minimax over two half-moves, in imagination).
   No RL. Expected to be weak: from random games the critic mostly
   learns to count stones.
2. **As 1, with better data.** Games from a stronger player than
   random would teach the critic more than material.
3. **Self-play with RL (AlphaZero, MuZero).** Strongest, but a project
   of its own, and the proposal explicitly says "not a reinforcement
   learning talk".
4. **Classic engine with a hand-written evaluation.** Strong, but does
   not use the model at all: against "No Rules, No Cheating".

## A point for the talk

One world model, many tasks, no retraining: the same model reaches
goal positions with one cost and would play to win with another.
A model-free RL agent learns one policy for one reward.

## Sources

* Y. LeCun: *A Path Towards Autonomous Machine Intelligence*, 2022.
* Meta AI: *Yann LeCun on a vision to make AI systems learn and reason
  like animals and humans* (describes the modules).
  <https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/>
* Y. LeCun, talk at Harvard, 2024-03-28 (slides): RL "requires insane
  amounts of trials".
  <https://cmsa.fas.harvard.edu/media/lecun-20240328-harvard_reduced.pdf>
