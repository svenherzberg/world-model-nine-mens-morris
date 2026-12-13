# No Rules, No Cheating: A World Model for Nine Men's Morris

A minimal world model in PyTorch, based on Meta's Joint Embedding
Predictive Architecture (JEPA). It learns how the board of Nine Men's
Morris changes after a move, without ever being told the rules, uses
that model to plan its way to a goal position, and plays against you
in the browser.

**Try it:** [play against the model in your browser](https://svenherzberg.github.io/world-model-nine-mens-morris/),
nothing to install.

Companion code for a talk submitted to PyCon DE 2027.

## Quickstart

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,viz]"   # viz: matplotlib, only for figures

# Play against the model right away: trained networks are included
python -m morris_world_model play
```

### Play in the browser, without installing anything

`build-site` turns the game into a static site: the model runs in the
visitor's browser with Python compiled to WebAssembly (Pyodide) and
numpy, no server needed. GitHub Pages publishes it from `main`:
<https://svenherzberg.github.io/world-model-nine-mens-morris/>.

```bash
python -m morris_world_model build-site --out site
python -m http.server --directory site   # then open localhost:8000
```

### Run the experiments on your own machine

Everything in `experiments/` also runs locally, on Linux or macOS,
inside the virtual environment above, and usually much faster than
in CI: the games use every CPU core.

```bash
pip install -e ".[viz]"
bash experiments/candidate.sh   # any script in experiments/
```

Generated games stay in `data/` and are reused by later runs.
[experiments/README.md](experiments/README.md) lists every script, the
question it answers and the note with its results.

### Train your own

Your own checkpoints in `checkpoints/` take precedence over the
included networks.

```bash
# 1. Record 1,000 random self-play games (a few seconds)
python -m morris_world_model generate

# 2. Train the world model (should take a few minutes on a laptop CPU)
python -m morris_world_model train

# 3. Let the model solve planning puzzles
python -m morris_world_model plan

# 4. Look inside the latent space (writes figures/latent_space.png)
python -m morris_world_model latent

# Run the tests
pytest
```

For a quick smoke test:

```bash
python -m morris_world_model generate --games 50
python -m morris_world_model train --epochs 2
python -m morris_world_model plan --puzzles 5
```

No GPU needed. The model is small enough to train on a laptop CPU.

## How it works

### Learning the dynamics

```
latent    = encoder(state)
predicted = predictor(latent, action)
target    = target_encoder(next_state)     # EMA copy of the encoder
loss      = || predicted - target ||^2
```

* **Data:** random self-play games, recorded as (state, action,
  next state) transitions. No reward, no labels, no notion of a good
  move.
* **Encoder:** board state to latent vector.
* **Predictor:** latent state plus move to predicted next latent state.
* **Target encoder:** a slowly moving average (EMA) of the encoder. It
  is not trained by gradient descent and provides stable targets,
  which keeps the latents from collapsing without needing a decoder.
* **Multi-step training:** by default the predictor imagines three
  moves ahead, each from its own previous prediction, and every step
  is compared with the real position. That is how the planner uses it.
  `--rollout-steps 1` gives plain single-step training.

### Planning

A puzzle gives a start and a goal position a few moves apart. The
planner imagines move sequences in latent space and picks the one
whose imagined outcome is closest to the goal:

```
latent = encoder(start)
latent = predictor(latent, move)           # once per move
cost   = || latent - target_encoder(goal) ||
```

The search is a beam search: at every depth, all legal moves of the
best candidates are imagined in one batch and the closest ones are
kept. The plan is then checked with the rules engine: does it really
reach the goal?

Both players' moves are planned. The planner answers "how do I get
from this position to that one?", not "how do I beat an opponent?".

### Relation to JEPA

This is an action-conditioned JEPA world model in the style of Meta's
V-JEPA 2-AC, with encoder and predictor trained jointly from scratch.
What we take from JEPA, how it compares to I-JEPA, V-JEPA and
V-JEPA 2-AC, and why we differ, is described in
[developer-notes/2026-12-05-relation-to-jepa.md](developer-notes/2026-12-05-relation-to-jepa.md).

### What the rules engine does, and what it doesn't

The rules engine in `game.py` generates the training games, lists the
legal candidate moves during planning (including who makes them) and
checks the result. Where a
move leads is never looked up: the model has to imagine it, and
everything it knows about that comes from observed transitions.

## Reading the output

Training prints one line per epoch:

```
epoch   1 | train loss x.xxxx | val loss x.xxxx | latent std x.xxx | successor acc xx.x%
```

* **val loss:** prediction error on games the model has never seen.
* **latent std:** how spread out the latents are. Close to zero means
  collapse: every position maps to the same point. If that happens,
  try `--variance-weight 1.0`.
* **successor acc:** for held-out positions, every legal move is
  played and the model has to tell which resulting position belongs to
  which move. Guessing scores about 1 / (number of legal moves).

The checkpoint keeps the epoch with the best successor accuracy,
marked `* best` in the output, not simply the last one.

Planning prints the start and goal board, the known solution, the
model's plan and whether the plan reaches the goal. With `--trace 3`
it also shows the three best imagined sequences at every search depth
and marks those that really reach the goal; `--show-failures` prints
every failed puzzle with the position the plan really ends in.

The imagined distance of the known solution shows how well the model
imagines it: if a wrong plan looks closer than the right one, the
model is wrong, not the search.

## Comparing with an LLM

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...
python -m morris_world_model llm --puzzles 20
```

`llm` gives an LLM exactly the planning demo's puzzles: the rules, the
point numbering, start and goal position as text (see
[docs/llm-prompt-example.txt](docs/llm-prompt-example.txt)). The LLM
has no tools and cannot try moves out. Its answer is checked with the
rules engine: parsed, every action legal, goal reached. All answers are
saved to `results/llm_answers.jsonl`.

On the same 50 puzzles per length, Claude Sonnet 5.5 solves 98%, 92%
and 96% with 4, 8 and 12 moves, in 7 to 41 seconds per puzzle. The
world model solves 96%, 84% and 52% (widest beam measured) in 10 ms
to 0.7 s, Claude Haiku 5.5 98%, 84% and 76%. The LLM is the better
planner here, the world model the 50 to 850 times faster and cheaper
one. Details:
[LLM baseline](developer-notes/2026-12-05-llm-baseline-results.md),
[checks before the talk](developer-notes/2026-12-06-talk-checks.md).

## Play in the browser

```bash
python -m morris_world_model play
```

![The board in the browser](docs/figures/play.png)

Opens a board in your browser (local server on port 8000, standard
library only). Place, move and take stones by clicking; legal points
are marked, mills highlighted, the opponent's last move is traced.
Start a new game as White or Black.

The opponent is the world model with a critic, a small network that
learned from game outcomes who is likely to win. Both are included
(`src/morris_world_model/pretrained/`, see the README there). To train
your own critic:

```bash
python -m morris_world_model teacher        # engine games to learn from
python -m morris_world_model train-critic --data data/transitions.npz data/teacher.npz
python -m morris_world_model play           # or --opponent random
python -m morris_world_model match          # 100 games against random moves
python -m morris_world_model match --opponent alphabeta --depth 2
```

To choose a move, the model imagines every legal move and every reply
of yours, assumes you pick the reply that is worst for it, and judges
the imagined positions with the critic: planning with a world model
and a critic, as in LeCun's architecture, no reinforcement learning.
The rules engine only referees (legal moves, whose turn, game over).
Expect a modest player: it scores about half the points against a
one-move alpha-beta engine and loses to deeper search
([notes](developer-notes/2026-12-05-lookahead.md)).

## Live demo and fallback recording

```bash
python demo/talk_demo.py --pause            # step by step, Enter to go on
python demo/talk_demo.py --train            # generate and train first
```

The demo solves puzzles with a search trace and prints the
latent-space probes, with your own trained model or the pretrained one
shipped with the package; `--train` generates games and trains first. In case the live demo fails on
stage, a recording of the same session is in
[docs/recordings/](docs/recordings/): `demo.cast` plays back with
`asciinema play docs/recordings/demo.cast` (install with
`brew install asciinema`), `demo.txt` is the plain transcript.
`--record <file.cast>` makes a new recording.

## Inside the latent space

`latent` encodes positions from 200 new games and asks what the
latent space knows. Linear probes try to read the game phase, the
material balance and the eventual winner off the latents, compared
with the same probes on the raw input. The figure shows a 2D PCA
projection of the latents, coloured by these three properties.

`--untrained` runs the same probes on a randomly initialised model of
the same shape, as a control. `--tsne PATH` (needs scikit-learn) adds
t-SNE maps of the raw board, the trained and the untrained model:

![t-SNE maps of the latent space](docs/figures/latent_tsne.png)

The trained model keeps the same information as the board, but
arranges its space by material: positions are close when the same side
is ahead. Raw board and untrained model show no such order
([notes](developer-notes/2026-12-06-talk-checks.md)).

## Project structure

```
src/morris_world_model/
├── game.py        # rules engine: board, mills, legal moves
├── encoding.py    # state and action <-> numbers for the network
├── data.py        # random self-play, train/val split, save/load
├── config.py      # all hyperparameters
├── model.py       # encoder, EMA target encoder, predictor
├── losses.py      # JEPA loss, optional anti-collapse term
├── tensors.py     # transitions as tensors, minibatches
├── evaluation.py  # validation loss, latent spread, successor accuracy
├── train.py       # training loop
├── planning.py    # beam search in latent space
├── puzzles.py     # start/goal puzzles and solution check
├── render.py      # boards and moves as text
├── demo.py        # planning demo
├── recording.py   # records terminal sessions as asciicasts
├── opponents.py   # the opponent interface and random moves
├── critic.py      # learns from game outcomes who is winning
├── model_player.py  # the world model as a player: imagine, judge, choose
├── match.py       # games between two computer players
├── engine.py      # alpha-beta engine: teacher and benchmark, never the player
├── teacher.py     # games of the engine against itself, for learning
├── session.py     # one game: human against an opponent
├── server.py      # local web server for the browser game
├── web/index.html # the board: SVG stones, clicks, animation
├── analysis.py    # positions, PCA and linear probes (NumPy only)
├── plots.py       # figures (matplotlib)
├── latent.py      # latent-space report for a trained model
├── llm_baseline.py  # the same puzzles for an LLM: prompt, parsing, check
├── llm_client.py  # Anthropic API access
├── device.py      # CPU / CUDA / MPS selection
└── cli.py         # command line: generate, train, train-critic, plan,
                   #   latent, llm, match, play
tests/             # rules, encoding, data, rendering, model, planner
experiments/       # reproducible experiment scripts
demo/              # the live demo of the talk
docs/              # example prompt, figures, demo recording
developer-notes/   # what we learned along the way
```

Experiments run on GitHub Actions on demand:

```bash
gh workflow run experiment.yml -f script=rollout_steps.sh
```

Every push runs linting, the tests and a full generate, train, plan
and latent run on Linux, plus the tests and a short smoke run on macOS
(Apple Silicon), on GitHub Actions (`.github/workflows/ci.yml`).

What we learned along the way, from design decisions to surprising
results, is collected in [`developer-notes/`](developer-notes/).

## Roadmap

- [x] Rules engine and random self-play data
- [x] JEPA world model and training loop
- [x] Planner: beam search towards a goal position in latent space
- [x] Search trace: how the planner ranks candidate sequences
- [x] Latent space: linear probes and figure
- [x] Live demo with a recorded fallback; CI on Linux and macOS
- [x] Browser game
- [x] The world model as a player: critic + lookahead, 100 of 100 games
      won against random moves
      ([notes](developer-notes/2026-12-05-world-model-as-player.md))
- [x] Alpha-beta engine as teacher and benchmark (step 3): with teacher
      games the model holds a one-move engine even and loses to deeper
      search ([notes](developer-notes/2026-12-05-teacher-ladder.md))
- [x] Lookahead of three turns measured: not worth it against depth 2
      ([notes](developer-notes/2026-12-05-lookahead.md))
- [x] Trained networks ship with the package; draws by repetition
- [x] Official draw rules (repetition, 50 moves without a mill), known
      to the model's search
      ([notes](developer-notes/2026-12-05-official-draw-rules.md))
- [x] Stronger player (branch `stronger-player`): 46% instead of 40%
      average against alpha-beta depth 1-3; sparring made it worse
      ([notes](developer-notes/2026-12-05-stronger-player.md))
- [x] Browser demo on GitHub Pages: the model plays in the page
      ([notes](developer-notes/2026-12-05-browser-demo.md))
- [ ] Learn from games against people (step 2)
- [x] LLM baseline: the LLM solves the puzzles too, up to 12 moves; the
      world model is 50-850 times faster
      ([notes](developer-notes/2026-12-05-llm-baseline-results.md))
- [x] Checks before the talk: latent space against an untrained
      control and as t-SNE maps; with random openings the stronger
      player scores 62% on average, the first one 40%; Claude Haiku
      and 12-move puzzles ([notes](developer-notes/2026-12-06-talk-checks.md))
- [x] Search budget (branch `search-budget`): with the LLM's time the
      world model matches Claude Sonnet at 8 moves (92%) and reaches
      72% at 12; merging copies in latent space gives the same in a
      fifteenth of the time; now model errors are the limit
      ([notes](developer-notes/2026-12-06-search-budget.md))
- [x] H-JEPA, first try (branch `h-jepa`): a macro model that jumps
      four moves and subgoals from it; no gain yet, free subgoals
      mislead the search
      ([notes](developer-notes/2026-12-06-h-jepa-first-try.md))
- [ ] Notebook that runs in Google Colab

## License

MIT
