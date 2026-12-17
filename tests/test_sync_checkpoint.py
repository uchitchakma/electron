"""Checks for the checkpoint hand-off script (no Kaggle calls)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import sync_checkpoint as sc  # noqa: E402


def test_find_latest_prefers_latest_pt(tmp_path):
    (tmp_path / "best.pt").write_bytes(b"best")
    (tmp_path / "latest.pt").write_bytes(b"latest")
    assert sc.find_latest(tmp_path).name == "latest.pt"


def test_find_latest_falls_back_to_newest(tmp_path):
    old = tmp_path / "old.pt"
    new = tmp_path / "new.pt"
    old.write_bytes(b"1")
    new.write_bytes(b"2")
    assert sc.find_latest(tmp_path) == new


def test_find_latest_raises_with_context(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        sc.find_latest(tmp_path)


def test_cli_parses(tmp_path):
    ckpt = tmp_path / "latest.pt"
    ckpt.write_bytes(b"x")
    assert sc.find_latest(ckpt.parent) == ckpt
