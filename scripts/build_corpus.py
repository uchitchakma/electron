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
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from electron.tokenizer import BPETokenizer

# (dataset id, config name, token share). Sources were chosen for quality, not size.
MIX: list[tuple[str, str | None, float]] = [
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.70),
    ("HuggingFaceTB/smollm-corpus", "python-edu", 0.15),
    ("roneneldan/TinyStories", None, 0.10),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.05),
]

# Code + math pass. `smollm-corpus/python-edu` is metadata-only (no text field);
# codeparrot-clean streams actual Python files. Same tokenizer as the base corpus.
CODE_MATH_MIX: list[tuple[str, str | None, float]] = [
    ("codeparrot/codeparrot-clean", None, 0.50),
    ("open-web-math/open-web-math", None, 0.15),
    ("HuggingFaceTB/finemath", "finemath-4plus", 0.10),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.20),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.05),
]

# General + code for the 300M rung. Code stays a minority after the 100M branch
# showed a 50% tail dose did not help; this spreads a moderate share over the run.
GENERAL_CODE_MIX: list[tuple[str, str | None, float]] = [
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.55),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10),
    ("roneneldan/TinyStories", None, 0.05),
    ("codeparrot/codeparrot-clean", None, 0.20),
    ("open-web-math/open-web-math", None, 0.05),
    ("HuggingFaceTB/finemath", "finemath-4plus", 0.05),
]

MIXES = {
    "base": MIX,
    "code-math": CODE_MATH_MIX,
    "general-code": GENERAL_CODE_MIX,
    "overtrain-v2": [
        ("codeparrot/codeparrot-clean", None, 0.40),
        ("open-web-math/open-web-math", None, 0.15),
        ("HuggingFaceTB/finemath", "finemath-4plus", 0.15),
        ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.25),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.05),
    ],
    "overtrain-v4": [
        ("codeparrot/codeparrot-clean", None, 0.55),
        ("HuggingFaceTB/finemath", "finemath-4plus", 0.15),
        ("open-web-math/open-web-math", None, 0.10),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.10),
        ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.10),
    ],
}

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


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level alphabet: every byte gets a printable unicode char."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def train_tokenizer_fast(texts: Iterable[str], vocab_size: int, log=print) -> BPETokenizer:
    """Learn 32k merges with the Rust `tokenizers` trainer, then convert to our format.

    The runtime tokenizer stays ours (BPETokenizer). Only merge *discovery* is
    delegated to the fast trainer; merges are replayed into our byte-pair ids.
    """
    import tempfile
    import time
    from pathlib import Path as _Path

    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    specials = list(BPETokenizer().special_tokens)
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    t0 = time.time()
    tk.train_from_iterator(list(texts), trainer=trainer)
    log(f"[corpus] fast tokenizer trained in {time.time()-t0:.1f}s (vocab {tk.get_vocab_size()})")

    with tempfile.TemporaryDirectory() as td:
        path = _Path(td) / "hf_tokenizer.json"
        tk.save(str(path))
        hf_merges = json.loads(path.read_text())["model"]["merges"]

    inv = {v: k for k, v in _bytes_to_unicode().items()}
    byte_to_id = {bytes([b]): b for b in range(256)}
    merges: list[tuple[int, int]] = []
    for merge in hf_merges:
        a, b = merge if isinstance(merge, (list, tuple)) else merge.split(" ", 1)
        ab = (bytes(inv[c] for c in a), bytes(inv[c] for c in b))
        if ab[0] in byte_to_id and ab[1] in byte_to_id:
            merges.append((byte_to_id[ab[0]], byte_to_id[ab[1]]))
            byte_to_id[ab[0] + ab[1]] = 256 + len(merges) - 1
    tok = BPETokenizer(merges, specials)
    log(f"[corpus] converted {len(merges)} merges -> {tok}")
    return tok


def train_tokenizer_slow(texts: Iterable[str], vocab_size: int, log=print) -> BPETokenizer:
    import time

    sample = "".join(texts)
    t0 = time.time()
    tok = BPETokenizer().train(sample, vocab_size=vocab_size)
    log(f"[corpus] pure-Python tokenizer trained in {time.time()-t0:.1f}s: {tok}")
    return tok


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
    errors: dict[str, int] = {}
    while total < target and shares:
        key = _pick(shares, written, total)
        try:
            text = next(streams[key])
        except StopIteration:
            log(f"[corpus] source exhausted: {key}")
            shares.pop(key)
            continue
        except Exception as e:  # a flaky stream must not kill a multi-hour run
            errors[key] = errors.get(key, 0) + 1
            log(f"[corpus] {key} error ({type(e).__name__}: {e}); skipping document")
            if errors[key] >= 5:
                log(f"[corpus] dropping source after 5 errors: {key}")
                shares.pop(key)
            continue
        errors[key] = 0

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


def verify_sources(stats: dict[str, dict], shares: dict[str, float], target_tokens: int,
                   min_ratio: float = 0.5) -> list[str]:
    """Problems with a finished build: a configured source that is empty or starved.

    Catches silent failures like a dataset whose stream yields no text (the
    python-edu case), which otherwise just shifts the whole mix unnoticed.
    """
    problems: list[str] = []
    for key, share in shares.items():
        got = int(stats.get(key, {}).get("tokens", 0))
        expected = target_tokens * share
        if got == 0:
            problems.append(f"{key}: 0 tokens (configured share {share:.0%})")
        elif got < expected * min_ratio:
            problems.append(f"{key}: {got/1e6:.1f}M tokens, far below "
                            f"{expected/1e6:.1f}M expected for share {share:.0%}")
    return problems


def collect_sample(mix: list[tuple[str, str | None, float]], max_chars: int, log=print) -> str:
    """Gather a tokenizer-training sample with the same source mix."""
    shares = {source_key(d, c): s for d, c, s in mix}
    streams = {source_key(d, c): iter(stream_documents(d, c)) for d, c, s in mix}
    written = {k: 0 for k in shares}
    errors: dict[str, int] = {}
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
            errors[key] = errors.get(key, 0) + 1
            if errors[key] >= 5:
                shares.pop(key)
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
    ap.add_argument("--tokenizer-backend", choices=["fast", "slow"], default="fast")
    ap.add_argument("--sample-mb", type=int, default=20, help="text used to train the tokenizer")
    ap.add_argument("--min-doc-tokens", type=int, default=50)
    ap.add_argument("--max-doc-tokens", type=int, default=100_000)
    ap.add_argument("--mix", choices=sorted(MIXES), default="base")
    ap.add_argument("--tokenizer", default=None,
                    help="reuse an existing tokenizer.json instead of training one")
    args = ap.parse_args()
    mix = MIXES[args.mix]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok_path = out / "tokenizer.json"
    if args.tokenizer:
        tok = BPETokenizer.load(args.tokenizer)
        tok.save(tok_path)
        print(f"[corpus] reusing tokenizer {tok} from {args.tokenizer}")
    elif tok_path.exists():
        tok = BPETokenizer.load(tok_path)
        print(f"[corpus] reusing tokenizer {tok}")
    else:
        sample = collect_sample(mix, args.sample_mb << 20)
        trainer = train_tokenizer_fast if args.tokenizer_backend == "fast" else train_tokenizer_slow
        tok = trainer([sample], args.vocab_size)
        tok.save(tok_path)

    # Measure encoding speed on a small slice before committing to the full run.
    probe = collect_sample(mix, 5 << 20)
    t0 = time.time()
    probe_ids = tok.encode(probe)
    rate = len(probe_ids) / max(time.time() - t0, 1e-9)
    print(f"[corpus] encode speed ~{rate/1e3:.0f}k tok/s on a 5 MB probe")
    if rate < 1e6:
        print("[corpus] WARNING: slow encode; consider --vocab-size 16384")

    summary = build_corpus(out, tok, args.target_tokens, args.val_tokens, mix=mix,
                           min_doc_tokens=args.min_doc_tokens, max_doc_tokens=args.max_doc_tokens)
    shares = {source_key(d, c): s for d, c, s in mix}
    total = max(summary["train_tokens"], 1)
    print("[corpus] source shares:")
    for key, share in shares.items():
        got = summary["sources"].get(key, {})
        print(f"  {key:58s} {got.get('tokens', 0)/1e6:9.1f}M  "
              f"{100*got.get('tokens', 0)/total:5.1f}%  docs={got.get('documents', 0)}")
    problems = verify_sources(summary["sources"], shares, args.target_tokens)
    if problems:
        print("[corpus] VERIFY FAILED:")
        for p in problems:
            print("  " + p)
        raise SystemExit(1)
    print("[corpus] verification passed")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = int(e.code or 0)
    # Hugging Face streaming leaves a non-daemon thread (and a multiprocessing
    # semaphore) alive, so the interpreter hangs forever at shutdown after all
    # files are written. Everything is flushed and closed by now: exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
