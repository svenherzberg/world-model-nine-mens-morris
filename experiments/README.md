# Experiments

Every number in the developer notes comes from one of these scripts.
Each script answers one question, says so in its header and names the
note with its results. They run in CI (the "Experiment" workflow,
started by hand with the script's name) or locally:

```bash
pip install -e ".[viz]"          # ".[llm]" for the LLM scripts
bash experiments/candidate.sh
```

Generated games are cached in `data/` and reused. `lib.sh` holds the
shared helpers (generate games once, print result files into the log).
The LLM scripts need `ANTHROPIC_API_KEY` and cost money: a few dollars
per run for Claude Sonnet, cents for Claude Haiku.

## Learning the dynamics and planning

| Script | Question | Results |
|--------|----------|---------|
| `rollout_steps.sh` | Does multi-step training make planning more reliable? | [multi-step training](../developer-notes/2026-12-05-multi-step-training.md) |
| `horizon2_failures.sh` | Which horizon-2 puzzles fail, and why? | [horizon-2 failures](../developer-notes/2026-12-05-horizon-2-failures.md) |
| `talk_assets.sh` | Demo recording and latent-space figure for the talk | [latent space](../developer-notes/2026-12-05-latent-space.md) |
| `latent_control.sh` | Does an untrained model of the same shape show the same structure? | [talk checks](../developer-notes/2026-12-06-talk-checks.md) |
| `latent_tsne.sh` | t-SNE maps: raw board, trained and untrained model | [talk checks](../developer-notes/2026-12-06-talk-checks.md) |

## Searching wider (branch `search-budget`)

| Script | Question | Results |
|--------|----------|---------|
| `search_budget.sh` | 12 moves with beams up to 65,536: what does the LLM's time buy? | [search budget](../developer-notes/2026-12-06-search-budget.md) |
| `search_budget_8.sh` | The same at 8 moves | [search budget](../developer-notes/2026-12-06-search-budget.md) |
| `search_merge.sh` | Does merging candidates imagined close together help? | [search budget](../developer-notes/2026-12-06-search-budget.md) |

## Planning on two levels (branch `h-jepa`)

| Script | Question | Results |
|--------|----------|---------|
| `h_jepa.sh` | Do a 4-move macro model, subgoals and re-imagined segment ends help at 8 and 12 moves? | [H-JEPA, first try](../developer-notes/2026-12-06-h-jepa-first-try.md) |

## Playing whole games

| Script | Question | Results |
|--------|----------|---------|
| `model_vs_random.sh` | How strong is the model as a player against random moves? | [world model as player](../developer-notes/2026-12-05-world-model-as-player.md) |
| `teacher_ladder.sh` | Do teacher games make the model play better? | [teacher ladder](../developer-notes/2026-12-05-teacher-ladder.md) |
| `lookahead_ladder.sh` | Does a lookahead of three turns help? | [lookahead](../developer-notes/2026-12-05-lookahead.md) |
| `lookahead_timing.sh` | Time per move at lookahead 1, 2, 3 | [lookahead](../developer-notes/2026-12-05-lookahead.md) |
| `final_model.sh` | Trains the networks that ship with the package | [shipped model](../developer-notes/2026-12-05-shipped-model.md) |
| `pretrained_check.sh` | Measures the shipped networks | [shipped model](../developer-notes/2026-12-05-shipped-model.md), [draw rules](../developer-notes/2026-12-05-official-draw-rules.md) |

## Making the player stronger

All in the [stronger player](../developer-notes/2026-12-05-stronger-player.md)
note unless said otherwise.

| Script | Question |
|--------|----------|
| `diagnose.sh` | Where is strength lost: imagination or judgement? |
| `critic_variants.sh` | Which critic plays best? |
| `world_variants.sh` | Does a world model that also saw teacher games help? |
| `quiescence.sh` | Does following mill-closing moves help? |
| `quiescence_matrix.sh` | Quiescence 0, 1, 2 against depth 1, 2, 3 |
| `sparring_rounds.sh` | Does learning from its own games help? |
| `candidate.sh` | The strongest candidate, trained from scratch |
| `stronger_check.sh` | Measures the candidate's networks |
| `baseline_check.sh` | Measures main's networks the same way |
| `depth3_ablation.sh` | Why did main's networks beat the candidate at depth 3? |
| `varied_openings.sh` | Do the comparisons hold with random openings? Results: [talk checks](../developer-notes/2026-12-06-talk-checks.md) |

## Comparing with an LLM

| Script | Question | Results |
|--------|----------|---------|
| `llm_smoke.sh` | Do the API key and the pipeline work? Three puzzles, not a result | – |
| `llm_baseline.sh` | The world model's puzzles (1-3 moves) for an LLM | [LLM baseline](../developer-notes/2026-12-05-llm-baseline-results.md) |
| `llm_long.sh` | Puzzles with 4, 6 and 8 moves | [LLM baseline](../developer-notes/2026-12-05-llm-baseline-results.md) |
| `beam_long.sh` | The world model with a wider beam on long puzzles | [LLM baseline](../developer-notes/2026-12-05-llm-baseline-results.md) |
| `llm_small.sh` | Claude Haiku, and 12 moves (stopped when the API credit ran out) | [talk checks](../developer-notes/2026-12-06-talk-checks.md) |
| `llm_haiku_long.sh` | Rerun: Haiku on 4, 8 and 12 moves | [talk checks](../developer-notes/2026-12-06-talk-checks.md) |
| `llm_sonnet_12.sh` | Rerun: Sonnet on 12 moves | [talk checks](../developer-notes/2026-12-06-talk-checks.md) |
