"""The live demo of the talk, step by step.

Usage::

    python demo/talk_demo.py                  # with the trained model
    python demo/talk_demo.py --pause          # Enter before each step
    python demo/talk_demo.py --train          # generate and train first
    python demo/talk_demo.py --record docs/recordings/demo.cast

Without --train it uses your own checkpoints, or the pretrained model
shipped with the package: nothing has to be trained on stage.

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
        "--train",
        action="store_true",
        help="generate games and train first instead of using a model",
    )
    parser.add_argument("--record", type=Path, help="asciicast to write")
    args = parser.parse_args()

    commands = PREPARE + SHOW if args.train else SHOW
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
