"""SFT data path: assistant-only masking and the packed window loader."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from electron.data import MaskedTokenDataset
from electron.tokenizer import BPETokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_sft  # noqa: E402


def test_format_example_masks_only_assistant():
    tok = BPETokenizer()  # byte-level, no merges, default specials
    ids, mask = build_sft.format_example(tok, "hi", "ctx", "ok")
    sp = tok.special_ids
    assert ids[0] == sp["<|user|>"]
    a = ids.index(sp["<|assistant|>"])
    assert mask[a] == 0 and all(m == 1 for m in mask[a + 1:])
    assert ids[-1] == sp["<|end|>"] and mask[-1] == 1
    assert sum(mask) == 3  # "ok" (2 byte tokens) + closing end token


def test_masked_dataset_aligns_targets(tmp_path):
    ids = np.arange(100, dtype=np.uint16)
    mask = np.zeros(100, dtype=np.uint8)
    mask[10:30] = 1
    (tmp_path / "ids.bin").write_bytes(ids.tobytes())
    (tmp_path / "mask.bin").write_bytes(mask.tobytes())

    ds = MaskedTokenDataset(tmp_path / "ids.bin", tmp_path / "mask.bin", seq_len=8)
    x, y = ds.get_batch(4, torch.device("cpu"))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    for i in range(4):
        s = int(x[i, 0])
        for j in range(8):
            expected = s + j + 1 if mask[s + j + 1] else -100
            assert int(y[i, j]) == expected


def test_masked_dataset_rejects_length_mismatch(tmp_path):
    (tmp_path / "ids.bin").write_bytes(np.arange(50, dtype=np.uint16).tobytes())
    (tmp_path / "mask.bin").write_bytes(np.zeros(49, dtype=np.uint8).tobytes())
    with pytest.raises(ValueError):
        MaskedTokenDataset(tmp_path / "ids.bin", tmp_path / "mask.bin", seq_len=8)


def test_chat_serving_prompt_matches_sft_training():
    """The chat template the server builds must equal the SFT training prompt ids."""
    tok = BPETokenizer()
    text = "What is a loop in Python?"
    ids, _ = build_sft.format_example(tok, text, "", "ignored response")
    assistant = tok.special_ids["<|assistant|>"]
    train_prompt = ids[:ids.index(assistant) + 1]

    served = f"<|user|>{text}<|end|><|assistant|>"
    assert tok.encode(served) == train_prompt
