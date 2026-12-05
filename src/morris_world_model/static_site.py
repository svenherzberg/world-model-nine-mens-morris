"""Build the browser demo: a static site that needs no server.

The site is the normal game page plus a small bridge (``web/
browser.js``) that runs the game with Pyodide in the browser, this
package's Python sources as a zip, and the networks exported to
numpy. Any static host serves it, e.g. GitHub Pages.
"""

from __future__ import annotations

import shutil
import zipfile
from importlib import resources
from pathlib import Path

# Python in the browser. A fixed version: the demo must not change
# under the talk's feet.
PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.3/full/pyodide.js"
# index.html marks where the browser demo adds its scripts.
SCRIPTS_MARKER = "<!-- browser demo: scripts -->"
PACKAGE = "morris_world_model"


def build_site(out: Path, networks: Path) -> list[Path]:
    """Write the site to ``out``; ``networks`` from export_numpy.

    Returns the files written.
    """
    out.mkdir(parents=True, exist_ok=True)
    web = resources.files(__package__).joinpath("web")
    page = web.joinpath("index.html").read_text()
    if SCRIPTS_MARKER not in page:
        raise ValueError(f"index.html lacks {SCRIPTS_MARKER!r}")
    scripts = (
        f'<script src="{PYODIDE_URL}"></script>\n'
        '<script src="browser.js"></script>'
    )
    files = [out / "index.html", out / "browser.js", out / f"{PACKAGE}.zip"]
    files[0].write_text(page.replace(SCRIPTS_MARKER, scripts))
    files[1].write_text(web.joinpath("browser.js").read_text())
    _zip_sources(files[2])
    if networks.resolve() != (out / "networks.npz").resolve():
        shutil.copyfile(networks, out / "networks.npz")
    files.append(out / "networks.npz")
    (out / ".nojekyll").write_text("")  # serve files as they are
    return files


def _zip_sources(path: Path) -> None:
    """The package's Python files, importable after unpacking."""
    root = Path(str(resources.files(__package__)))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(root.glob("*.py")):
            archive.write(source, f"{PACKAGE}/{source.name}")
