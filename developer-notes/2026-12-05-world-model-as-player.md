# The world model as a player: why this way, first results, next steps

**Context:** the [previous note](2026-12-05-playing-to-win.md) listed
four ways to make the model play to win. Decision: **option 1, the way
LeCun's architecture does it**: a critic learned from observed game
outcomes, plus planning with the world model. No reinforcement
learning.

## Why this way

* **It completes the architecture we already have.** Encoder, world
  model and planner were there; the critic was the missing module.
* **It keeps the talk's story.** Planning by imagining outcomes, not
  learning a policy by trial and error. The proposal promises "not a
  reinforcement learning talk".
* **One world model, many tasks.** The same networks solve goal
  puzzles (cost: distance to the goal) and now play games (cost: the
  critic). Nothing about the world model was retrained.
* **It is honest about the rules.** The engine referees (legal moves,
  whose turn, game over). Where a move leads and how good that is, the
  model imagines and judges itself.

## What was built

| Commit    | Change                                                   |
|-----------|----------------------------------------------------------|
| `eaa5789` | `critic.py`: latent → probability that White wins, trained on outcomes of 2,000 random games |
| `801f30f` | `model_player.py`: imagine every move and reply, assume the worst reply, judge with the critic |
| `073a28d` | `match.py`, `match` command; `play` uses the model by default |
| `389b280` | CI trains a critic and plays a short match |
| `9770507` | `experiments/model_vs_random.sh` |

How the model chooses a move: imagine every legal move with the
predictor, then every reply, assume the reply that is worst for the
model (minimax over two turns; a mill and its removal count as one
turn), judge the imagined end positions with the critic, play the move
with the best worst case.

## First results

GitHub Actions run `47495396597`, CPU, default settings.

* **Critic:** 113,619 positions from the 1,343 decided games among
  2,000 random games. On held-out games it predicts the winner in
  87.7% of positions.
* **Against random moves, 100 games each, colours alternating:**

| Lookahead                      | Wins | Draws | Losses | Time for 100 games |
|--------------------------------|-----:|------:|-------:|-------------------:|
| 2 turns (own turn and reply)   | 100  | 0     | 0      | 29 s               |
| 1 turn (critic only)           | 99   | 0     | 1      | 5 s                |

## Interpretation

* **The model plays, and it plays with purpose.** It never loses to
  random moves with the full lookahead.
* **Random moves are too weak to measure more.** Both settings win
  almost everything, so the value of the lookahead stays invisible.
  This result does *not* mean the model is strong: the critic learned
  from random games and mostly counts stones. A person should beat it.
* **Fast enough for the browser.** Moves take a fraction of a second
  on a CPU.

## Where it goes

1. **Done: step 1**, critic plus lookahead, as above.
2. **Next: learn from people (step 2).** Save every game played in the
   browser, retrain the critic with those games mixed in, measure the
   effect. One game gives only one outcome, so this needs many games
   before it shows; for the talk it is still the story "it lost to me
   and learned from it". Supervised, LeCun-conform.
3. **Then: a teacher and a benchmark (step 3).** A small alpha-beta
   engine with a hand-written evaluation, used only to *generate
   better games* for the critic and to *measure* the model, never to
   play in its place. Against it, lookahead depth and critic quality
   finally become measurable.

What we deliberately do not do:

* **Self-play with reinforcement learning** (AlphaZero style): the
  strongest path, but a different talk.
* **The Malom perfect-play database:** 12 GB compressed, Windows only,
  no public interface.
* **The engine as the player:** would make the world model pointless.

## For the talk

A short live game fits into part 4 ("the model in action"), next to
the search trace. The key sentence: the same world model that solves
puzzles plays games, because only the cost changed.

## Open questions

* How strong is it against a person? (Sven's first games.)
* Does a deeper lookahead (3 turns) pay off against a stronger
  opponent, and what does it cost in time?
* How much better does the critic get from human or engine games
  than from random ones?
