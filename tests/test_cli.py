from __future__ import annotations

from pathlib import Path

import pytest

from morris_world_model import cli


def test_pretrained_network_replaces_a_missing_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shipped = tmp_path / "pretrained"
    shipped.mkdir()
    (shipped / "world_model.pt").write_bytes(b"weights")
    monkeypatch.setattr(cli, "PRETRAINED_DIR", shipped)
    monkeypatch.chdir(tmp_path)
    default = Path("checkpoints/world_model.pt")

    assert (
        cli._own_or_pretrained(default, default) == shipped / "world_model.pt"
    )

    own = Path("checkpoints/world_model.pt")
    own.parent.mkdir()
    own.write_bytes(b"own weights")
    assert cli._own_or_pretrained(default, default) == default


def test_explicit_paths_never_fall_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shipped = tmp_path / "pretrained"
    shipped.mkdir()
    (shipped / "world_model.pt").write_bytes(b"weights")
    monkeypatch.setattr(cli, "PRETRAINED_DIR", shipped)
    explicit = tmp_path / "mine.pt"
    default = Path("checkpoints/world_model.pt")
    assert cli._own_or_pretrained(explicit, default) == explicit
