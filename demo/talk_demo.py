"""The live demo of the talk, step by step.

Usage::

    python demo/talk_demo.py                  # everything
    python demo/talk_demo.py --pause          # Enter before each step
    python demo/talk_demo.py --skip-training  # reuse the checkpoint
    python demo/talk_demo.py --record docs/recordings/demo.cast

With --record, the session is saved as an asciicast plus a text
transcript: the fallback if the live demo fails on stage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from morris_world_model.recording import CastRecorder

MODULE = [sys.executable, "-m", "morris_world_model"]

PREPARE = [
    [*MODULE, "generate"],
    [*MODULE, "train"],
]
SHOW = [
    [*MODULE, "plan", "--puzzles", "20", "--show", "1", "--trace", "3"],
    [*MODULE, "latent", "--no-figure"],
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pause", action="store_true", help="wait for Enter before each step"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="only plan and inspect, reusing checkpoints/world_model.pt",
    )
    parser.add_argument("--record", type=Path, help="asciicast to write")
    args = parser.parse_args()

    commands = SHOW if args.skip_training else PREPARE + SHOW
    recorder = CastRecorder(title="World model for Nine Men's Morris")
    for command in commands:
        if args.pause:
            input("[Enter] next step ")
        if recorder.run(command, display=_display(command)) != 0:
            raise SystemExit(f"failed: {' '.join(command)}")

    if args.record is not None:
        recorder.save(args.record, args.record.with_suffix(".txt"))


def _display(command: list[str]) -> str:
    """The command as the audience would type it."""
    return " ".join(["python", *command[1:]])


if __name__ == "__main__":
    main()
