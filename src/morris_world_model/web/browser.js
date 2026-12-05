// The browser demo: the model plays in this browser, no server needed.
//
// Pyodide runs Python compiled to WebAssembly. It loads this package
// and the exported networks, and every request of the page goes to
// morris_world_model.browser instead of a server. Nothing is stored
// or sent anywhere.
"use strict";

(() => {
  const python = (async () => {
    const pyodide = await loadPyodide();
    await pyodide.loadPackage("numpy");
    const [code, networks] = await Promise.all([
      fetch("morris_world_model.zip").then((r) => r.arrayBuffer()),
      fetch("networks.npz").then((r) => r.arrayBuffer()),
    ]);
    pyodide.unpackArchive(code, "zip", { extractDir: "/home/pyodide" });
    pyodide.FS.writeFile("/home/pyodide/networks.npz",
                         new Uint8Array(networks));
    pyodide.runPython(`
import sys
sys.path.insert(0, "/home/pyodide")
from morris_world_model.browser import BrowserGame
browser_game = BrowserGame("/home/pyodide/networks.npz")
`);
    return pyodide.globals.get("browser_game");
  })();

  window.morrisBrowser = {
    loading: ["Loading Python and the model into your browser …",
              "The first time this takes a few seconds."],
    hint: "Reload the page to start again.",
    async call(path, body) {
      const browserGame = await python;
      // Python blocks the page while it thinks: let "thinking" show.
      await new Promise((resolve) => setTimeout(resolve, 30));
      const request = body === undefined ? "" : JSON.stringify(body);
      const data = JSON.parse(browserGame.handle(path, request));
      if (data.error) throw new Error(data.error);
      return data;
    },
  };
})();
