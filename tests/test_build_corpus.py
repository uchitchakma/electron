"""Checks for the streaming corpus builder (no network: streams are faked)."""

import json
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


def test_code_math_mix_preset_has_code_and_math():
    shares = {bc.source_key(d, c): s for d, c, s in bc.CODE_MATH_MIX}
    assert any(k.startswith("codeparrot/") for k in shares)
    assert any("math" in k for k in shares)
    assert abs(sum(shares.values()) - 1.0) < 1e-9


def test_cli_reuses_tokenizer_with_code_math_mix(tmp_path, monkeypatch):
    docs = {bc.source_key(d, c): [
                f"doc {i} Once upon a time there was a little girl." for i in range(120)]
            for d, c, _ in bc.CODE_MATH_MIX}

    def fake_stream(dataset_id, config, split="train"):
        yield from docs[bc.source_key(dataset_id, config)]

    monkeypatch.setattr(bc, "stream_documents", fake_stream)
    monkeypatch.setattr(bc, "collect_sample", lambda mix, max_chars, log=print: SAMPLE)

    def fail_train(*a, **k):  # reusing --tokenizer must not retrain
        raise AssertionError("tokenizer was retrained despite --tokenizer")

    monkeypatch.setattr(bc, "train_tokenizer_fast", fail_train)

    tok = _tok()
    tok_path = tmp_path / "base_tok.json"
    tok.save(tok_path)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "build_corpus.py", "--out", str(out), "--mix", "code-math",
        "--tokenizer", str(tok_path), "--target-tokens", "300",
        "--val-tokens", "80", "--min-doc-tokens", "10",
    ])
    bc.main()

    loaded = BPETokenizer.load(out / "tokenizer.json")
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(SAMPLE) == tok.encode(SAMPLE)
    assert (out / "train.bin").stat().st_size == 300 * 2
    stats = json.loads((out / "stats.json").read_text())
    assert stats["train_tokens"] == 300
    assert set(stats["sources"]) == set(docs)
    tokens = {k: v["tokens"] for k, v in stats["sources"].items()}
    assert tokens["codeparrot/codeparrot-clean"] > 0
    assert any("math" in k and n > 0 for k, n in tokens.items())


def test_verify_sources_flags_empty_and_underfed():
    shares = {"a/good": 0.5, "b/empty": 0.25, "c/starved": 0.25}
    stats = {
        "a/good": {"tokens": 500_000, "documents": 10},
        "b/empty": {"tokens": 0, "documents": 0},
        "c/starved": {"tokens": 10_000, "documents": 1},
    }
    problems = bc.verify_sources(stats, shares, target_tokens=1_000_000)
    text = "\n".join(problems)
    assert "b/empty" in text and "0 tokens" in text
    assert "c/starved" in text and "far below" in text
    assert "a/good" not in text


def test_verify_sources_passes_healthy_mix():
    shares = {"a": 0.5, "b": 0.5}
    stats = {"a": {"tokens": 480_000}, "b": {"tokens": 520_000}}
    assert bc.verify_sources(stats, shares, target_tokens=1_000_000) == []


def test_general_code_mix_preset_has_code_and_math():
    assert abs(sum(s for _, _, s in bc.GENERAL_CODE_MIX) - 1.0) < 1e-9
    keys = [f"{d}:{c}" if c else d for d, c, _ in bc.GENERAL_CODE_MIX]
    assert any('codeparrot' in k for k in keys)
    assert any('fineweb' in k for k in keys)
    assert any('math' in k for k in keys)
