# The ladder: where the model stands, and what teacher games bring

**Context:** design in the [previous note](2026-12-05-engine-and-teacher.md).
Experiment `experiments/teacher_ladder.sh`, GitHub Actions run
`47504968576` (commit `2df9197`), CPU. 50 games per rung, colours
alternating; a game without a winner after 300 actions is a draw.

## Observation

Data:

* Random games (1,000): 682 decided. Critic on them: 86.4% of
  held-out positions get the winner right.
* Teacher games (2,000, engine depth 2, 20 % random moves): 1,999
  decided, 137,547 transitions, about 69 actions per game. Critic on
  random + teacher games: 78.2%.
* World model on random + teacher games: successor accuracy 100%.

The ladder, from the model's point of view (wins / draws / losses):

| Opponent           | A: random data | B: + teacher critic | C: + teacher world model |
|--------------------|---------------:|--------------------:|-------------------------:|
| Random moves       | 50 / 0 / 0     | 50 / 0 / 0          | 49 / 1 / 0               |
| Alpha-beta depth 1 | 8 / 24 / 18    | 12 / 19 / 19        | 14 / 22 / 14             |
| Alpha-beta depth 2 | 0 / 5 / 45     | 0 / 22 / 28         | 0 / 15 / 35              |
| Alpha-beta depth 3 | 0 / 37 / 13    | 0 / 39 / 11         | 0 / 40 / 10              |

As a score (win 1, draw ½):

| Opponent           | A   | B   | C   |
|--------------------|----:|----:|----:|
| Alpha-beta depth 1 | 40% | 43% | 50% |
| Alpha-beta depth 2 | 5%  | 22% | 15% |
| Alpha-beta depth 3 | 37% | 39% | 40% |

Run time: teacher games 19 minutes, one ladder about 8 to 9 minutes,
the whole experiment 53 minutes.

## Interpretation

* **The ladder works.** Random moves cannot tell the models apart; the
  engine can.
* **The model plays at about the level of a one-move engine.** With
  teacher data it holds depth 1 even (50%), and it never beats depth 2
  or 3.
* **Teacher games help, mainly the critic.** Against depth 2 the score
  rises from 5% to 22% when only the critic learns from teacher games
  (A → B). Teaching the world model as well (C) does not add a clear
  gain; B vs. C is within the noise of 50 games (roughly ±14 points).
* **The critic's accuracy dropped, which is expected.** Teacher games
  are more balanced; their winner is harder to predict from a position
  than in random games, where whoever has more stones usually wins.
  Lower accuracy on harder data, better play.
* **The depth-3 draws are suspicious.** The strongest opponent draws
  most games instead of winning them, more often than depth 2. Likely
  the engine runs into the 300-action limit: its simple evaluation
  sees no progress, so it shuffles stones, and the model survives
  without being good. A hypothesis; game lengths were not logged.

## Consequence

* For playing against people, use the critic trained with teacher
  games (`train-critic --data data/transitions.npz data/teacher.npz`).
* Read draws against the engine with care until repetitions are
  handled.
* The experiment ran 53 of the allowed 60 minutes: the workflow
  timeout should go up before experiments get bigger.

## Next steps

* **Look deeper:** a lookahead of three turns for the model. Its
  imagination errors grow with depth, so this is a real question.
* **Better teacher:** more teacher games, or depth 3, and a critic
  trained on teacher games only.
* **Draws:** log game lengths and detect repeated positions, so a
  draw means a draw.
* **Step 2 still open:** learning from games against people. With the
  ladder, its effect can now be measured.

## For the talk

An honest result: a model that learned the rules from watching, and
what is good from watching better players, reaches the level of a
one-move search. It plans in imagination, the engine computes exactly.
That gap is the cost of imagination, and it shrank when the model
watched better games.
