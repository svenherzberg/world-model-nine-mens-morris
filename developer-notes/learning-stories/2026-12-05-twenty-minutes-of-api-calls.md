# Twenty minutes of API calls

*A learning story from testing the talk's central claim. The numbers
are in [the LLM baseline results](../2026-12-05-llm-baseline-results.md).*

## The claim

The talk was proposed with a strong opening: an LLM asked to plan in
Nine Men's Morris produces fluent text that looks like a plan, but
next-token prediction has no mechanism for simulating consequences.
"A structural limitation, not a capability gap that a better prompt
or a larger model will close." The world model, by contrast, imagines
the outcome of every move before it commits.

It sounded right, and it was the hook for the whole talk. It had
never been tested.

## The test

The comparison was built early and run late, on purpose: once, on the
finished model, so it would not have to be repeated. The LLM got
exactly the puzzles the world model solves: a start position, a goal
position, and the task to find the moves in between. Everything a
human would need, as text: the rules, the lines, both positions. No
tools, no code, just reasoning in words and a JSON answer that the
rules engine checks move by move.

A smoke test before had solved three of three. That should have been
a warning; it was filed as "works".

## Twenty minutes later

300 puzzles, one API call each, one after the other. Twenty minutes
later the LLM had solved all of them. Every single move legal. The
world model had solved 298, in a few seconds.

The structural limitation did not show up. Writing about the future,
step by step, was enough to plan correctly three moves ahead.

## What was left

Not nothing. The world model needed under 20 milliseconds per puzzle
on a laptop CPU, the LLM between two and six seconds per puzzle
through an API. The world model is 1.4 MB and runs in a browser tab;
the LLM is a large model in a data centre. The difference is real,
but it is a difference of cost, not of ability.

## Longer puzzles, then

Maybe the limitation shows up further ahead? Puzzles with 4, 6 and 8
moves between start and goal. The LLM solved 98%, 98% and 92%, taking
7 to 16 seconds and up to 4,000 tokens of reasoning per puzzle. The
world model fell to 74% and 72%. Half of that was its own search
giving up on the right path too early; with a wider search it reached
92% and 84%, still behind, still fifty times faster.

So the strong form of the talk's opening claim did not survive the
data, and the talk is better for it: on these puzzles the LLM is the
better planner, and the world model the much cheaper one.

## Twelve moves, and a run that ran out of money

One more try, a day later: 12 moves, and a small LLM next to the large
one. Halfway through, the experiment stopped, not because the puzzles
ran out but the API credit did. After a top-up of 20 euros, the rest
cost about three dollars.

At 12 moves the large LLM still solved 96%, taking 40 seconds and
about 5,000 tokens per puzzle, five cents each. The world model fell
to 30%, 52% with its widest search. The small LLM did break down, to
76%, writing even more than the large one to get there. So far the
limit of planning in text shows up in the size of the model, not in
the method.

## What we take from it

* **Test the claim before you build on it.** The claim was the hook of
  the talk and had never met data. A three-of-three smoke test was a
  result, not a formality.
* **"LLMs can't" ages fast.** Statements about what language models
  cannot do are the first to break; statements about what they cost
  hold up.
* **Measure the difference you are left with.** Seconds against
  milliseconds, an API against a megabyte on a laptop: that is not a
  footnote. A game engine or a robot that weighs thousands of futures
  per decision cannot wait seconds for each. That is when a world
  model is the right tool, and it is a better story than the one we
  started with.
