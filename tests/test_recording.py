from __future__ import annotations

import json
import sys
from pathlib import Path

from morris_world_model.recording import CastRecorder


def test_recording_writes_a_playable_cast(tmp_path: Path) -> None:
    recorder = CastRecorder(width=80, height=24, title="test")
    code = recorder.run([sys.executable, "-c", "print('hello'); print('bye')"])
    cast_path = tmp_path / "demo.cast"
    recorder.save(cast_path, tmp_path / "demo.txt")

    assert code == 0
    header, *events = cast_path.read_text().splitlines()
    assert json.loads(header)["version"] == 2
    frames = [json.loads(event) for event in events]
    times = [frame[0] for frame in frames]
    assert times == sorted(times)
    assert all(frame[1] == "o" for frame in frames)
    output = "".join(frame[2] for frame in frames)
    assert "hello\r\n" in output and "bye\r\n" in output
    transcript = (tmp_path / "demo.txt").read_text()
    assert transcript.startswith("$ ") and "hello\nbye\n" in transcript


def test_prompt_line_can_hide_the_interpreter_path(tmp_path: Path) -> None:
    recorder = CastRecorder()
    recorder.run([sys.executable, "-c", "pass"], display="python -c pass")
    recorder.save(tmp_path / "demo.cast", tmp_path / "demo.txt")
    assert (tmp_path / "demo.txt").read_text().startswith("$ python -c pass")
