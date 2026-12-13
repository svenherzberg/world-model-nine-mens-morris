# The talk

Slides for "No Rules, No Cheating: Teaching a Neural Network to Play
Nine Men's Morris", PyCon DE 2027 in Heidelberg, and for the longer
internal version of the talk.

The deck lives as a Claude Slides artifact:
<https://claude.ai/artifact/88H8kddZF4855AXyqSPnVD>. Edit and present
it there; Share › Export downloads it as PowerPoint or PDF.
`slides/` here is a copy of its source, version of 13 December 2026,
so that the deck's history sits next to the code and the notes it
draws on. [`slides.pdf`](slides.pdf) is the PDF export of the same
version, to read or share without opening the deck.

## What is in `slides/`

* `deck.json`: title, slide order, sections, typefaces.
* `deck.css`: colours, type scale and the shared layout classes.
* `slides/<id>.html`: one slide each, with the speaker notes in the
  slide's `<aside>`.

The two pictures are uploaded copies of figures in this repository:

| In the slides                              | File                          |
|--------------------------------------------|-------------------------------|
| `/_blob/be467ae6127de8b1d2f46ef9ad6cec3b`  | `docs/figures/play.png`       |
| `/_blob/24ea62fdc424c850b9cb46339e8907c9`  | `docs/figures/latent_tsne.png`|

## Structure

| Part                                      | Slides | Minutes |
|-------------------------------------------|-------:|--------:|
| Two ways to plan                          | 4      | 4       |
| JEPA: predicting in latent space          | 4      | 6       |
| Building it in PyTorch                    | 5      | 7       |
| The model in action (live demo)           | 3      | 5       |
| World model against LLM                   | 4      | 4       |
| Where this goes, take-aways, questions    | 3      | 2       |
| Backup and internal long version          | 9      |         |

## Where the numbers come from

Every number on a slide is from a developer note on `main`; the
newest ones are the
[search budget](../developer-notes/2026-12-06-search-budget.md) and
[H-JEPA, first try](../developer-notes/2026-12-06-h-jepa-first-try.md)
(pull requests #4 and #5). The experiments behind them are listed in
[experiments/README.md](../experiments/README.md).

Before the talk: check the browser demo's address on the demo and the
last slide, and update the counts of experiments and notes on the
last slides.
