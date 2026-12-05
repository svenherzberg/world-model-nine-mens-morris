"""The browser demo, without a browser: the built site's Python runs
the game with numpy alone. No PyTorch needed."""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from morris_world_model.static_site import (
    PYODIDE_URL,
    SCRIPTS_MARKER,
    build_site,
)
from test_numpy_networks import _random_networks

# Runs in a fresh interpreter that cannot import PyTorch, as in the
# browser: the unpacked site's package plays a game through the same
# requests the page sends.
PLAY = """
import json, sys

class NoTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("no PyTorch in the browser")

sys.meta_path.insert(0, NoTorch())
sys.path.insert(0, sys.argv[1])
from morris_world_model.browser import BrowserGame

game = BrowserGame(sys.argv[2])
answers = [json.loads(game.handle("/api/new", '{"human": "black"}'))]
move = answers[0]["legal"][0]
answers.append(json.loads(game.handle("/api/move", json.dumps(move))))
answers.append(json.loads(game.handle("/api/move", '{"kind": "jump"}')))
answers.append(json.loads(game.handle("/api/nowhere")))
print(json.dumps(answers))
"""


def _site(tmp_path: Path) -> Path:
    networks = tmp_path / "exported.npz"
    np.savez(networks, **_random_networks()._arrays)
    site = tmp_path / "site"
    build_site(site, networks)
    return site


def test_the_site_has_everything(tmp_path: Path) -> None:
    site = _site(tmp_path)
    names = {path.name for path in site.iterdir()}
    assert {"index.html", "browser.js", "networks.npz"} <= names
    page = (site / "index.html").read_text()
    assert PYODIDE_URL in page and SCRIPTS_MARKER not in page
    assert page.index("browser.js") < page.index('"use strict"')


def test_the_sites_python_plays_without_pytorch(tmp_path: Path) -> None:
    site = _site(tmp_path)
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(site / "morris_world_model.zip") as archive:
        archive.extractall(unpacked)
    result = subprocess.run(
        [sys.executable, "-I", "-c", PLAY, str(unpacked)]
        + [str(site / "networks.npz")],
        capture_output=True,
        text=True,
        check=True,
    )
    new, moved, bad, unknown = json.loads(result.stdout)
    assert new["human"] == "black" and len(new["history"]) == 1  # model
    assert len(moved["history"]) == 3  # our move and the model's answer
    assert "error" in bad and "error" in unknown
