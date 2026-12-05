# How strong can the player get? (branch `stronger-player`)

**Task (Sven):** make the player as strong as possible, on a branch of
its own, creatively. The limits of the talk stay: no rules inside the
model, no imitation of the engine's evaluation, moves are chosen by
planning, under 2 s per move.

**Starting point:** the shipped networks with lookahead 2 score
24% against alpha-beta depth 2 (100 games, official draw rules), 20%
in the 200-game measurements below.

All measurements: 200 games against alpha-beta depth 2 unless said
otherwise, the model alternating colours. With 200 games a result has
a standard error of about 2.5 points; differences under 5 points are
noise.

## 1. Diagnosis: imagination or judgement?

The model can go wrong in two places: the world model imagines a
position wrongly, or the critic judges it wrongly. A diagnostic player
(`diagnostics.py`, `match --oracle-latents`) searches the same way but
hands the critic the *real* positions, read from the referee; it is a
measuring device, not a player. Run `47525362807`:

| Player                    | Lookahead | Points | Move time Ø / max |
|---------------------------|----------:|-------:|------------------:|
| model                     | 2         | 20%    | 0.01 / 0.2 s      |
| oracle (real positions)   | 2         | 24%    | 0.01 / 0.2 s      |
| model                     | 3         | 21%    | 0.20 / 9.3 s      |
| oracle (real positions)   | 3         | 15%    | 0.13 / 9.9 s      |
| model (40 games)          | 4         | 31%    | 0.77 / 6.1 s      |

* **Imagination is not the bottleneck.** Perfect imagination gains at
  most a few points. The critic's judgement is.
* **Odd lookahead does not help, even lookahead might.** At lookahead 3
  the search ends after the model's own move: whether the opponent can
  close a mill next is left to the critic, which misses it (the
  horizon effect). That points to tactics at the edge of the search.
* Move times explode when a side is down to three stones and may fly
  anywhere: dozens of moves per turn.

## 2. Search: alpha-beta, nearer wins first

`215bc47`: alpha-beta instead of plain minimax, the critic ordering
the moves; a test checks that it finds the same best move. Wins are
worth 2 minus a little per action, so a certain win beats every
hopeful position and the model finishes instead of dawdling.

## 3. Critic variants: no gain

Run `47526125991`, all on the shipped world model:

| Critic                                  | Points |
|-----------------------------------------|-------:|
| as shipped                              | 20%    |
| draws count as 1/2 (`--draws`)          | 21%    |
| also imagined positions (`--imagined-steps 4`) | 15% |
| both                                    | 17%    |
| both, 256 hidden units                  | 18%    |

Draws raise the critic's accuracy in naming the winner (76% to 79%)
but not its play. Training on imagined positions changes nothing
either: imagined and real latents are judged equally well (the
validation loss is the same for both), which fits the diagnosis.
Draws as 1/2 stay, because they match the search's value of a draw.

## 4. World model trained on teacher games too: the first real gain

So far the world model had only seen random games. Run `47527092243`,
random + teacher games, critic with draws and imagined positions:

| World model                  | Points | Goal puzzles (horizon 3) |
|------------------------------|-------:|-------------------------:|
| shipped (random games)       | 17–21% | 95 / 100                 |
| + teacher games, 3 rollout steps | 26% | 98 / 100                |
| + teacher games, 5 rollout steps | 27% | 98 / 100                |

About 7 points, near three standard errors: real. That seems to
contradict the diagnosis, which found imagination good enough. A
likely explanation (not tested separately): the critic works on the
encoder's latents, and an encoder that has seen real play represents
its positions better, so the critic gets better features to judge.
