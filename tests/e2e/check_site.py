"""Open the built browser demo in a real browser and play one move.

Needs Playwright with Chromium and the internet (Pyodide comes from a
CDN), so it runs in the Pages workflow, not with the unit tests:

    python tests/e2e/check_site.py site
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

READY = "() => game !== null && game.legal.length > 0 && !busy"
ANSWERED = "() => game.history.length >= 2 && !busy"


def check(site: Path) -> None:
    handler = functools.partial(SimpleHTTPRequestHandler, directory=site)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    errors: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "console",
            lambda message: (
                message.type == "error" and errors.append(message.text)
            ),
        )
        start = time.perf_counter()
        page.goto(url)
        page.wait_for_function(READY, timeout=180_000)
        print(f"loaded in {time.perf_counter() - start:.1f} s")
        target = page.evaluate("() => game.legal[0].target")
        start = time.perf_counter()
        page.click(f'[data-point="{target}"]')
        page.wait_for_function(ANSWERED, timeout=120_000)
        print(
            f"placed on {target}; the model answered within "
            f"{time.perf_counter() - start:.1f} s"
        )
        print("message:", page.inner_text("#message"))
        page.screenshot(path=str(site.parent / "site-check.png"))
        browser.close()
    server.shutdown()
    if errors:
        raise SystemExit("errors in the page:\n" + "\n".join(errors))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
