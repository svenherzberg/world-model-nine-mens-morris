# Developer notes

What we learned while building this, in the order we learned it:
decisions, surprises, failed ideas and open questions. These notes are
raw material for the talk and a memory aid for later.

Two kinds of text live here:

* **Notes** (this folder): short, factual records of one observation
  each, with numbers and commits.
* **Learning stories** (`learning-stories/`): the bigger lessons told
  as a story, from the first clue to what we learned. Written for the
  talk and for anyone who wants the "why" without reading every note.

## Conventions

* One file per insight, named `YYYY-MM-DD-short-title.md`, so the files
  sort by date.
* Every note says what was observed, where it comes from (commit, CI
  run, command) and what follows from it.
* Numbers are copied from real runs, never estimated.
* Notes are not rewritten when we learn more. A later note refers back
  instead, so the path of discovery stays visible.

Suggested structure:

```
# Title
Context:       what we were doing
Observation:   what happened, with numbers
Interpretation: what we think it means
Consequence:   what we changed or will change
Open questions
```

## Index

| Date       | Note |
|------------|------|
| 2026-12-05 | [Design decisions of the first version](2026-12-05-design-decisions.md) |
| 2026-12-05 | [First training run: accuracy peaks, then drops](2026-12-05-first-training-run.md) |
| 2026-12-05 | [The planner reorders moves](2026-12-05-planner-transpositions.md) |
| 2026-12-05 | [Why the planner fails: the model, not the search](2026-12-05-planner-failures.md) |
| 2026-12-05 | [Multi-step training: fewer planner failures, stable training](2026-12-05-multi-step-training.md) |
| 2026-12-05 | [Horizon-2 failures: the model swapped the colours](2026-12-05-horizon-2-failures.md) |
| 2026-12-05 | [How this model relates to JEPA](2026-12-05-relation-to-jepa.md) |
| 2026-12-05 | [The right first move does not look best](2026-12-05-search-trace.md) |
| 2026-12-05 | [What the latent space knows, and why PCA does not show it](2026-12-05-latent-space.md) |
| 2026-12-05 | [LLM baseline: design (not run yet)](2026-12-05-llm-baseline-design.md) |
| 2026-12-05 | [Preparing the demo: macOS, recording, and small traps](2026-12-05-talk-infrastructure.md) |
| 2026-12-05 | [Playing to win: what is missing, and how LeCun would add it](2026-12-05-playing-to-win.md) |
| 2026-12-05 | [The world model as a player: why this way, first results, next steps](2026-12-05-world-model-as-player.md) |
| 2026-12-05 | [An engine as teacher and benchmark: design](2026-12-05-engine-and-teacher.md) |
| 2026-12-05 | [The ladder: where the model stands, and what teacher games bring](2026-12-05-teacher-ladder.md) |
| 2026-12-05 | [Looking three turns ahead: helps against the weak engine, not the strong one](2026-12-05-lookahead.md) |
| 2026-12-05 | [The shipped model: what it is and how it plays](2026-12-05-shipped-model.md) |
| 2026-12-05 | [Official draw rules, and why the model has to be told them](2026-12-05-official-draw-rules.md) |
| 2026-12-05 | [How strong can the player get? (branch `stronger-player`)](2026-12-05-stronger-player.md) |
| 2026-12-05 | [The browser demo: the model plays in the visitor's browser](2026-12-05-browser-demo.md) |
| 2026-12-05 | [LLM baseline: the LLM solves the puzzles too](2026-12-05-llm-baseline-results.md) |
| 2026-12-06 | [Checks before the talk: latent space, varied openings, a small LLM, 12 moves](2026-12-06-talk-checks.md) |
| 2026-12-06 | [The LLM's time for the world model: search was the limit, now the model is](2026-12-06-search-budget.md) |
| 2026-12-06 | [H-JEPA, first try: two levels do not help yet](2026-12-06-h-jepa-first-try.md) |

## Learning stories

| Date       | Story |
|------------|-------|
| 2026-12-05 | [The model knew where, but not who](learning-stories/2026-12-05-the-model-knew-where-but-not-who.md) |
| 2026-12-05 | [The opponent nobody trained for](learning-stories/2026-12-05-the-opponent-nobody-trained-for.md) |
| 2026-12-05 | [Twenty minutes of API calls](learning-stories/2026-12-05-twenty-minutes-of-api-calls.md) |
