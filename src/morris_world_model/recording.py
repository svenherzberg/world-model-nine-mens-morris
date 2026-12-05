"""Record terminal sessions as asciicasts, e.g. as a fallback for a demo.

The recorder runs commands, shows their output live and stores it with
its real timing in the asciicast v2 format. Play the result with
``asciinema play demo.cast`` or embed it with the asciinema web player.
A plain-text transcript is written alongside.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path


class CastRecorder:
    def __init__(self, width: int = 110, height: int = 40, title: str = ""):
        self.width = width
        self.height = height
        self.title = title
        self._start = time.monotonic()
        self._events: list[tuple[float, str]] = []
        self._transcript: list[str] = []

    def output(self, text: str) -> None:
        """Show ``text`` now and record it with the current time."""
        sys.stdout.write(text)
        sys.stdout.flush()
        elapsed = round(time.monotonic() - self._start, 3)
        self._events.append((elapsed, text.replace("\n", "\r\n")))
        self._transcript.append(text)

    def run(self, command: Sequence[str], display: str | None = None) -> int:
        """Run ``command``, record its prompt line and output.

        ``display`` is what the prompt line shows instead of the real
        command, e.g. ``python`` instead of the interpreter's full path.
        """
        self.output(f"$ {display or ' '.join(command)}\n")
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                self.output(line)
        self.output("\n")
        return process.returncode

    def save(self, cast_path: Path, transcript_path: Path | None) -> None:
        cast_path.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "version": 2,
            "width": self.width,
            "height": self.height,
            "idle_time_limit": 2.0,
            "title": self.title,
        }
        with cast_path.open("w") as cast:
            cast.write(json.dumps(header) + "\n")
            for elapsed, text in self._events:
                cast.write(json.dumps([elapsed, "o", text]) + "\n")
        if transcript_path is not None:
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text("".join(self._transcript))
