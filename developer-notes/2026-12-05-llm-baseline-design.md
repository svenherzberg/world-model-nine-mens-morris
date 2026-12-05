# LLM baseline: design

*Results: [the LLM solves the puzzles too](2026-12-05-llm-baseline-results.md).*

**Context:** the talk opens with the claim that an LLM produces text
that looks like a plan but cannot check whether it works. To back this
with numbers instead of a single example, the LLM gets exactly the
world model's puzzles (`a795eaf`).

**Status:** run on 5 December 2026, see the results note. Decision: run it once the rest of the project is stable,
so the comparison does not have to be repeated after later changes.

## Design decisions

* **Same puzzles.** Same seed (0) and opening depth (60 plies) as the
  planning experiments, 100 puzzles per horizon 1, 2 and 3. The LLM
  numbers can be put next to the world model's directly.
* **Everything a human would need, as text.** Rules, the list of all
  16 lines, the point numbering, both positions as a picture and as
  lists, whose turn it is, pieces in hand, a pending removal. The full
  prompt for one puzzle is in
  [docs/llm-prompt-example.txt](../docs/llm-prompt-example.txt).
* **No tools.** The LLM cannot run code or try moves out. This is the
  comparison the talk makes: planning by generating text versus
  planning by imagining outcomes. An LLM with a code tool could write
  a search and would likely solve every puzzle; that is a different
  question and should be said in the talk.
* **Free reasoning, fixed answer format.** The LLM may think step by
  step; only the last JSON object of the form `{"actions": [...]}`
  counts.
* **Three checks by the rules engine**, reported separately: answer
  parsed, every action legal (right player, allowed move), goal
  reached. "Legal but wrong" and "illegal" are different failures and
  both interesting.
* **Every answer is kept** (`results/llm_answers.jsonl`), so failures
  can be quoted in the talk word for word.

## How to run

Repository secret `ANTHROPIC_API_KEY`, then the experiment
`llm_baseline.sh` (default model `claude-sonnet-5-5`, about 300
requests). Locally: `pip install -e ".[llm]"`, set the key, run
`python -m morris_world_model llm`.

## Open questions

* Which models? A fast and a strong one show whether model size or
  reasoning effort changes the picture.
* With extended thinking enabled, the LLM effectively searches in
  text. Worth a separate run: it tests the talk's claim more fairly.
