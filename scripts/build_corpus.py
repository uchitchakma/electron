"""Build a mixed training corpus from public Hugging Face datasets.

Streams documents, filters them, learns a byte-level BPE tokenizer, and writes
flat uint16 token files that `electron.train` memory-maps.

The 100M model's corpus (design: docs/superpowers/specs/2026-12-17-tiny-deepseek-design.md):

  python scripts/build_corpus.py --out data100m --target-tokens 1000000000 \
      --val-tokens 20000000 --vocab-size 32768

Nothing is downloaded whole: documents are streamed and encoded one at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from electron.tokenizer import BPETokenizer

# (dataset id, config name, token share). Sources were chosen for quality, not size.
MIX: list[tuple[str, str | None, float]] = [
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.70),
    ("HuggingFaceTB/smollm-corpus", "python-edu", 0.15),
    ("roneneldan/TinyStories", None, 0.10),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.05),
]

TEXT_FIELDS = ("text", "content", "story", "code")


def source_key(dataset_id: str, config: str | None) -> str:
    return f"{dataset_id}:{config}" if config else dataset_id


def stream_documents(dataset_id: str, config: str | None, split: str = "train") -> Iterator[str]:
    """Yield document text from a streaming Hugging Face dataset."""
    from datasets import load_dataset  # lazy: tests monkeypatch this function

    ds = load_dataset(dataset_id, name=config, split=split, streaming=True)
    for row in ds:
        text = None
        for field in TEXT_FIELDS:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                text = value
                break
        if text:
            yield text


def _digest(text: str) -> bytes:
    return hashlib.sha1(text.encode("utf-8", "ignore")).digest()


def _pick(shares: dict[str, float], written: dict[str, int], total: int) -> str:
    """Weighted fair queuing: the source furthest below its token share."""
    return max(shares, key=lambda k: shares[k] * total - written.get(k, 0))


def _run_phase(streams: dict, shares: dict[str, float], written: dict[str, int],
               stats: dict, seen: set[bytes], tokenizer: BPETokenizer, writer,
               target: int, min_doc_tokens: int, max_doc_tokens: int, log,
               count_bytes: bool = False) -> tuple[int, int]:
    """Write up to `target` tokens, keeping the source mix proportional."""
    total = n_bytes = 0
    shares = dict(shares)
    while total < target and shares:
        key = _pick(shares, written, total)
        try:
            text = next(streams[key])
        except StopIteration:
            log(f"[corpus] source exhausted: {key}")
            shares.pop(key)
            continue
        except Exception as e:  # a flaky stream must not kill a multi-hour run
            log(f"[corpus] {key} error ({type(e).__name__}: {e}); skipping document")
            continue

        digest = _digest(text)
        if digest in seen:
            stats[key]["skipped_duplicate"] += 1
            continue
        seen.add(digest)

        ids = tokenizer.encode(text)
        if len(ids) < min_doc_tokens:
            stats[key]["skipped_short"] += 1
            continue
        if len(ids) > max_doc_tokens:
            stats[key]["skipped_long"] += 1
            continue

        take = min(len(ids), target - total)
        np.asarray(ids[:take], dtype=np.uint16).tofile(writer)
        total += take
        written[key] += take
        stats[key]["tokens"] += take
        stats[key]["documents"] += 1
        if count_bytes:
            n_bytes += len(text.encode("utf-8"))
    return total, n_bytes


def build_corpus(out_dir: str | Path, tokenizer: BPETokenizer, target_tokens: int,
                 val_tokens: int, mix: list[tuple[str, str | None, float]] = MIX,
                 min_doc_tokens: int = 50, max_doc_tokens: int = 100_000,
                 log=print) -> dict:
    """Stream `mix`, tokenize, and write `train.bin`, `val.bin`, `stats.json`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert tokenizer.vocab_size < 65536, "uint16 token files need vocab_size < 65536"
    tokenizer.save(out_dir / "tokenizer.json")

    shares = {source_key(d, c): s for d, c, s in mix}
    streams = {source_key(d, c): iter(stream_documents(d, c)) for d, c, s in mix}
    stats = {k: {"tokens": 0, "documents": 0, "skipped_short": 0, "skipped_long": 0,
                 "skipped_duplicate": 0} for k in shares}
    seen: set[bytes] = set()
    t0 = time.time()

    # Validation first, with its own share accounting so it stays representative.
    with open(out_dir / "val.bin", "wb") as val_f:
        val_written = {k: 0 for k in shares}
        val_tokens_written, val_bytes = _run_phase(
            streams, shares, val_written, stats, seen, tokenizer, val_f,
            val_tokens, min_doc_tokens, max_doc_tokens, log, count_bytes=True)

    with open(out_dir / "train.bin", "wb") as train_f:
        train_written = {k: 0 for k in shares}
        train_tokens_written, _ = _run_phase(
            streams, shares, train_written, stats, seen, tokenizer, train_f,
            target_tokens, min_doc_tokens, max_doc_tokens, log)

    elapsed = time.time() - t0
    summary = {
        "train_tokens": train_tokens_written,
        "val_tokens": val_tokens_written,
        "val_bytes": val_bytes,
        "vocab_size": tokenizer.vocab_size,
        "sources": stats,
        "seconds": round(elapsed, 1),
        "tokens_per_second": round((train_tokens_written + val_tokens_written) / max(elapsed, 1e-9)),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2))
    log(f"[corpus] wrote {train_tokens_written/1e6:.1f}M train + {val_tokens_written/1e6:.1f}M val "
        f"tokens in {elapsed/60:.1f} min -> {out_dir}")
    return summary


def collect_sample(mix: list[tuple[str, str | None, float]], max_chars: int, log=print) -> str:
    """Gather a tokenizer-training sample with the same source mix."""
    shares = {source_key(d, c): s for d, c, s in mix}
    streams = {source_key(d, c): iter(stream_documents(d, c)) for d, c, s in mix}
    written = {k: 0 for k in shares}
    parts: list[str] = []
    total = 0
    while total < max_chars and shares:
        key = _pick(shares, written, total)
        try:
            text = next(streams[key])
        except StopIteration:
            shares.pop(key)
            continue
        except Exception:
            continue
        parts.append(text)
        written[key] += len(text)
        total += len(text)
    log(f"[corpus] tokenizer sample: {total/1e6:.1f} MB from {len(parts)} documents")
    return "".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data100m")
    ap.add_argument("--target-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--sample-mb", type=int, default=20, help="text used to train the tokenizer")
    ap.add_argument("--min-doc-tokens", type=int, default=50)
    ap.add_argument("--max-doc-tokens", type=int, default=100_000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
        print(f"[corpus] reusing tokenizer {tok}")
    else:
        sample = collect_sample(MIX, args.sample_mb << 20)
        t0 = time.time()
        tok = BPETokenizer().train(sample, vocab_size=args.vocab_size)
        print(f"[corpus] tokenizer trained in {time.time()-t0:.1f}s: {tok}")
        tok.save(tok_path)

    # Measure encoding speed on a small slice before committing to the full run.
    probe = collect_sample(MIX, 5 << 20)
    t0 = time.time()
    probe_ids = tok.encode(probe)
    rate = len(probe_ids) / max(time.time() - t0, 1e-9)
    print(f"[corpus] encode speed ~{rate/1e3:.0f}k tok/s on a 5 MB probe")
    if rate < 1e6:
        print("[corpus] WARNING: slow encode; consider --vocab-size 16384")

    build_corpus(out, tok, args.target_tokens, args.val_tokens,
                 min_doc_tokens=args.min_doc_tokens, max_doc_tokens=args.max_doc_tokens)


if __name__ == "__main__":
    main()
