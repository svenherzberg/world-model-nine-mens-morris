# The browser demo: the model plays in the visitor's browser

**Decision (Sven):** a public demo as a GitHub Page only, without
collecting games. GitHub Pages serves static files and runs no
Python; a Python server open to the internet would need sessions per
visitor, protection against overload and upkeep. So the model runs
in the page itself.

## How

* **The search needs no PyTorch** (`e1743e5`): it asks
  its networks three things, perceive, imagine, judge (`Networks` in
  `model_player.py`). `TorchNetworks` answers with the trained
  modules, `NumpyNetworks` with plain numpy.
* **numpy networks** (`f49fcb0`, `numpy_networks.py`): the encoder, predictor and
  critic are small MLPs, two matrix products per layer, LayerNorm and
  GELU. numpy has no error function for GELU; an approximation
  (Abramowitz and Stegun) is accurate to 1.5e-7, and scipy would be a
  heavy download. Tests compare with PyTorch: outputs within 1e-5,
  and the same moves from the shipped networks.
* **Python in the browser:** Pyodide 314.0.3 from the jsDelivr CDN,
  fixed so the demo cannot change under the talk. `web/browser.js`
  loads it with numpy, unpacks this package's sources and the
  networks, and hands every request of the page to `browser.py`.
* **One game logic for both:** `api.py` answers the page's three
  requests; `server.py` (local) and `browser.py` (demo) both use it.
* **The site:** `python -m morris_world_model build-site` writes
  `site/`: the page, the bridge, the sources (65 KB) and the networks
  (0.9 MB). Nothing is stored or sent anywhere.

## Checked

* Unit tests: the built site's Python plays a game in a fresh
  interpreter that cannot import PyTorch, as in the browser.
* The Pages workflow (`.github/workflows/pages.yml`) opens the site in
  Chromium, waits for Python and the model, places a stone and waits
  for the answer; any error in the page fails it. First run: loaded in
  4.0 s, the model answered within 1.2 s (with the animation).

## To publish

1. Make the repository public (planned before 6 January anyway).
2. Settings → Pages → Build and deployment → Source: "GitHub Actions".
3. Merge into `main`: the workflow publishes from there only.

## Limits

* Pyodide comes from a CDN: without internet, or if jsDelivr is down,
  the page cannot start. For the talk, the local `play` is the
  fallback.
* The first visit loads Python and numpy, about 10 MB; the browser
  caches it.
