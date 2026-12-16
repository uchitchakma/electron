"""Checks for the streaming corpus builder (no network: streams are faked)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_corpus as bc  # noqa: E402

from electron.tokenizer import BPETokenizer  # noqa: E402

SAMPLE = ("Once upon a time there was a little girl. She liked to play with her dog. "
          "The dog was happy. They ran in the garden. " * 40)


def _tok() -> BPETokenizer:
    return BPETokenizer().train(SAMPLE, vocab_size=300, verbose=False)


def _fake_streams(monkeypatch, docs: dict[str, list[str]]) -> None:
    def fake(dataset_id, config, split="train"):
        yield from docs[dataset_id]

    monkeypatch.setattr(bc, "stream_documents", fake)


def test_build_corpus_respects_mix_and_writes_uint16(tmp_path, monkeypatch):
    docs = {
        "aaa": [f"aaa story number {i}. The girl played. " * 30 for i in range(60)],
        "bbb": [f"bbb story number {i}. The dog ran. " * 30 for i in range(60)],
    }
    _fake_streams(monkeypatch, docs)
    stats = bc.build_corpus(
        tmp_path, _tok(), target_tokens=400, val_tokens=100,
        mix=[("aaa", None, 0.75), ("bbb", None, 0.25)], min_doc_tokens=10,
        log=lambda *a: None,
    )
    assert stats["train_tokens"] == 400
    assert stats["val_tokens"] == 100
    assert stats["val_bytes"] > 0
    assert (tmp_path / "train.bin").stat().st_size == 400 * 2
    assert (tmp_path / "val.bin").stat().st_size == 100 * 2
    assert stats["sources"]["aaa"]["tokens"] > stats["sources"]["bbb"]["tokens"]
    assert (tmp_path / "tokenizer.json").exists()
    assert (tmp_path / "stats.json").exists()


def test_build_corpus_skips_duplicates_and_empty_sources(tmp_path, monkeypatch):
    same = "The same little story about a cat. " * 30
    _fake_streams(monkeypatch, {"dup": [same] * 40, "empty": []})
    stats = bc.build_corpus(
        tmp_path, _tok(), target_tokens=500, val_tokens=50,
        mix=[("dup", None, 0.5), ("empty", None, 0.5)], min_doc_tokens=5,
        log=lambda *a: None,
    )
    assert stats["sources"]["dup"]["skipped_duplicate"] > 0
    assert stats["sources"]["empty"]["tokens"] == 0
    # Only one unique document exists, so training cannot reach the target.
    assert stats["train_tokens"] == 0


def test_build_corpus_rejects_large_vocab(tmp_path, monkeypatch):
    class FakeTok:
        vocab_size = 70000

        def save(self, path):  # pragma: no cover - must not be reached
            raise AssertionError("save must not run before the vocab check")

    _fake_streams(monkeypatch, {"a": ["hello world " * 20]})
    with pytest.raises(AssertionError, match="vocab_size"):
        bc.build_corpus(tmp_path, FakeTok(), target_tokens=10, val_tokens=5,
                        mix=[("a", None, 1.0)], log=lambda *a: None)


def test_fast_tokenizer_matches_our_format():
    tok = bc.train_tokenizer_fast([SAMPLE], vocab_size=400, log=lambda *a: None)
    assert tok.vocab_size <= 400
    assert tok.special_tokens == BPETokenizer().special_tokens
    text = "Once upon a time, the dog ran in the garden."
    assert tok.decode(tok.encode(text)) == text
