"""Checkpoint sync helpers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import sync_checkpoint as sc  # noqa: E402

LISTING = """name             size  creationDate
---------  ----------  --------------------------
latest.pt  1208320913  2026-12-19 06:36:29.545000
"""


def test_parse_dataset_files_listing():
    assert sc.parse_dataset_files_listing(LISTING) == 1208320913


def test_parse_dataset_files_listing_missing():
    assert sc.parse_dataset_files_listing("name size\n", "latest.pt") is None
