# How strong can the player get? (branch `stronger-player`)

> **Later (6 December):** with random openings the comparison changes:
> 62% against 40% on average, and the depth-3 weakness was mostly a
> few repeated games. See
> [Checks before the talk](2026-12-06-talk-checks.md#2-varied-openings-the-depth-3-weakness-was-mostly-a-few-repeated-games).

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
measuring device, not a player. `experiments/diagnose.sh`, run
`47525362807`:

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

`experiments/critic_variants.sh`, run `47526125991`, all on the
shipped world model:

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

So far the world model had only seen random games.
`experiments/world_variants.sh`, run `47527092243`, random + teacher
games, critic with draws and imagined positions:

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

## 5. Quiescence: tactics at the edge of the search

`f1ae2a9`: where the lookahead ends, the search follows mill-closing
moves for up to N more turns (`--quiescence N`), as chess engines
follow captures. A quiet move stays possible, so the critic's
judgement is a floor (or ceiling) and only improved upon. The referee
says which moves close a mill (`Referee.moves_again`), as it already
says whose turn it is; the model learns no rule.

With the new networks (run `47536849519`): 26% without, 29% with
quiescence 2, and 38 instead of 24 wins: the model now takes the
chances it used to leave on the board. Move time 0.07 s on average,
2.3 s at most (positions where a side may fly).

## 6. The new networks, measured in full

`experiments/candidate.sh` trained them (section 4 with draws as 1/2,
5 rollout steps); they ship on this branch. `experiments/
stronger_check.sh`, run `47541513373`, lookahead 2, quiescence 2:

| Opponent                 | Games | W / D / L      | Points |
|--------------------------|------:|----------------|-------:|
| Random moves             | 50    | 50 / 0 / 0     | 100%   |
| Alpha-beta depth 1       | 100   | 80 / 9 / 11    | 84%    |
| Alpha-beta depth 2       | 200   | 38 / 39 / 123  | 29%    |
| Alpha-beta depth 3 (never used for any choice) | 100 | 3 / 42 / 55 | 24% |

Goal puzzles (horizon 3): 98 of 100. Move time 0.03–0.06 s on
average, 1.8 s at most.

The fair "before": main's networks measured the same way
(`experiments/baseline_check.sh`, run `47542532489`; same opponents,
games and seeds, lookahead 2 as on main, no quiescence):

| Opponent           | main: W / D / L | Points | branch: Points |
|--------------------|-----------------|-------:|---------------:|
| Random moves       | 50 / 0 / 0      | 100%   | 100%           |
| Alpha-beta depth 1 | 33 / 48 / 19    | 57%    | **84%**        |
| Alpha-beta depth 2 | 8 / 53 / 139    | 17%    | **29%**        |
| Alpha-beta depth 3 | 1 / 88 / 11     | **45%**| 24%            |
| Goal puzzles       | 95 / 100        |        | 98 / 100       |

Much stronger against depth 1 and 2, but weaker against depth 3, the
opponent never used for any choice. Main's networks draw 88 of 100
games against it; the branch's lose 55, in short games (34 actions on
average against 49).

## 7. Quiescence helps against depth 1 and 2, hurts against depth 3

Networks or quiescence? `experiments/depth3_ablation.sh` and
`experiments/quiescence_matrix.sh` (runs `47543381086`,
`47544377020`), lookahead 2, same seeds as above:

| Networks | Quiescence | Depth 1 | Depth 2 | Depth 3 | Average |
|----------|-----------:|--------:|--------:|--------:|--------:|
| main     | 0          | 57%     | 17%     | 45%     | 40%     |
| main     | 2          |         |         | 34%     |         |
| branch   | 0          | 50%     | 26%     | 43%     | 40%     |
| branch   | 1          | 87%     | 26%     | 24%     | 46%     |
| branch   | 2          | 84%     | 29%     | 24%     | 46%     |

* **The new networks alone** help against depth 2 (+9 points), not
  against depth 1 or 3.
* **Quiescence** is worth more than 30 points against depth 1, a few
  against depth 2, and costs about 20 against depth 3, with both sets
  of networks. Against depth 3 the model then trades its many draws
  for losses in short games: following its own captures, it walks
  into lines that an engine looking three moves ahead punishes, and
  the threats that are not captures it cannot see.
* **Choice:** quiescence 2, the best average over the three depths
  (tied with 1, ahead against depth 2, the main benchmark). It is the
  default of `play` and `match` on this branch now.

With main's networks, quiescence hurts even against depth 2
(`experiments/quiescence.sh`, run `47531056066`, stopped after the
lookahead-2 rows): 17% without, 11% with quiescence 2 or 4, 16% with
lookahead 1 and quiescence 2. Looking further along captures is only
as good as the critic that judges where they end: with the weaker
critic it misleads, with the better one it helps.

How many distinct games such a match really contains is an open
question: no random opening moves, so variety comes only from the
engine breaking ties at random. Quiescence 1 and 2 produced exactly
the same results against depth 3, which hints at few distinct games.

## 8. Sparring: learning from its own games made it worse

`experiments/sparring_rounds.sh`, run `47530291724` (main's world
model, critic with draws as 1/2; stopped during the last measurement).
Each round: 2,000 games of the model against depth 1, depth 2 and
itself, then the critic retrained on everything so far:

| Round | Games for the critic | Depth 2 (200) | Depth 3 (50) |
|------:|---------------------:|--------------:|-------------:|
| 0     | 6,000                | 24%           | 45%          |
| 1     | 8,000                | 20%           | 37%          |
| 2     | 10,000               | 16%           | 33%          |

Steadily worse. The outcomes of the model's own games say that it
mostly loses from the positions it reaches, but not which move lost:
the credit-assignment problem that reinforcement learning solves with
very many games and gradual policy changes. A few rounds of outcome
labels from a weak, fixed player add noise rather than knowledge.
For the talk this is an honest data point on LeCun's advice: "use
experience to correct the critic" needs much more than this.

## Summary

| Player                                    | D1  | D2  | D3  | Average |
|-------------------------------------------|----:|----:|----:|--------:|
| main (as shipped)                         | 57% | 17% | 45% | 40%     |
| **branch** (new networks, quiescence 2)   | 84% | 29% | 24% | **46%** |

What made it stronger: a world model that also saw teacher games, a
critic that counts draws, alpha-beta search and quiescence on top.
What did not: critic variants, deeper or odd lookahead, sparring.
The limits held throughout: no rules in the model, no engine
evaluation copied, moves chosen by planning, 0.03-0.07 s per move on
average (single moves up to about 2 s where a side may fly).

**Update, 6 December:** with two random opening moves per side, the
branch player scores 82%, 54% and 50% against depth 1, 2 and 3 (first
player: 49%, 26%, 44%); the depth-3 games above held only 39 distinct
games ([talk checks](2026-12-06-talk-checks.md)).

## Next steps, on a local machine

Everything here runs locally and much faster than in CI (README,
"Run the experiments on your own machine"). Worth trying, in order:

1. **Fix the depth-3 weakness.** Ideas: quiescence only for the
   model's own mills or only for the opponent's; teacher games of a
   depth-3 engine for world model and critic; lookahead 4 with
   quiescence now that alpha-beta makes it affordable.
2. **More varied measurements.** Random opening moves in matches
   (as in sparring), so that 200 games are 200 different games; then
   repeat the key comparisons.
3. **Sparring only on the new networks, with care**, e.g. weighting
   recent games, or only against itself, if at all.

Keep depth 3 (or 4) as the opponent no decision is made against.
