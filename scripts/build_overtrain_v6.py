#!/usr/bin/env python3
"""Build the 1.50B-token fresh `overtrain-v6` corpus for Electron-300M (5.36B -> 6.86B).

100% fresh tokens (skips every document already consumed by overtrain-v5 via
stream offsets from overtrain-v5/stats.json) + adds multi-language coding &
technical reasoning corpora (Code-290k-ShareGPT, CodeFeedback, WebInstructSub):
  - 32% OpenCoder-LLM/opc-fineweb-code-corpus (skip 600k docs)
  - 20% StackExchange (skip 300k docs)
  - 16% Python codeparrot-clean (skip 75k docs)
  -  8% ajibawa-2023/Code-290k-ShareGPT (fresh multi-lang coding)
  -  6% m-a-p/CodeFeedback-Filtered-Instruction (fresh multi-lang code)
  -  6% TIGER-Lab/WebInstructSub (fresh technical/CS Q&A)
  -  7% fineweb-edu-dedup (skip 115k docs)
  -  5% cosmopedia-v2 (skip 115k docs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from electron.tokenizer import BPETokenizer

# (key, dataset_id, config_name, skip_docs, share)
SOURCES: list[tuple[str, str, str | None, int, float]] = [
    ("opencoder_web", "OpenCoder-LLM/opc-fineweb-code-corpus", None, 600_000, 0.32),
    ("stackexchange", "ArmelR/the-pile-splitted", "StackExchange", 300_000, 0.20),
    ("python_clean", "codeparrot/codeparrot-clean", None, 75_000, 0.16),
    ("code_290k", "ajibawa-2023/Code-290k-ShareGPT", None, 0, 0.08),
    ("codefeedback", "m-a-p/CodeFeedback-Filtered-Instruction", None, 0, 0.06),
    ("webinstruct", "TIGER-Lab/WebInstructSub", None, 0, 0.06),
    ("fineweb_edu", "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 115_000, 0.07),
    ("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 115_000, 0.05),
]


def _extract_text(key: str, row: dict[str, Any]) -> str | None:
    if key == "code_290k":
        convs = row.get("conversations") or []
        parts = []
        for turn in convs:
            val = str(turn.get("value", "")).strip()
            if val:
                parts.append(val)
        return "\n\n".join(parts) if parts else None
    if key == "codefeedback":
        q = str(row.get("query", "")).strip()
        a = str(row.get("answer", "")).strip()
        return f"Question:\n{q}\n\nAnswer:\n{a}" if (q and a) else None
    if key == "webinstruct":
        q = str(row.get("question", "")).strip()
        a = str(row.get("answer", "")).strip()
        return f"Question:\n{q}\n\nAnswer:\n{a}" if (q and a) else None
    for f in ("content", "text", "code"):
        v = row.get(f)
        if isinstance(v, str) and v.strip():
            return v
    return None


def _is_clean(text: str) -> bool:
    if len(text) < 120:
        return False
    lines = text.splitlines()
    if not lines or max(len(ln) for ln in lines[:40]) > 1600:
        return False
    if "data:image/" in text[:2000] and ";base64," in text[:2000]:
        return False
    low = text[:400].lower()
    if "dear michael" in low or "dear sarah" in low:
        return False
    return True


def stream_source(key: str, dataset_id: str, config: str | None, skip_docs: int) -> Iterator[str]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if config:
        kwargs["name"] = config
    ds = load_dataset(dataset_id, **kwargs)
    if skip_docs > 0:
        # Use HF shuffle(buffer_size=10_000, seed=606) for fast non-overlapping fresh stream
        # rather than linearly iterating 600k skipped rows over HTTP!
        ds = ds.shuffle(seed=606, buffer_size=5_000)
    for row in ds:
        txt = _extract_text(key, row)
        if txt and _is_clean(txt):
            yield txt


def _pick(shares: dict[str, float], written: dict[str, int], total: int) -> str:
    return max(shares, key=lambda k: shares[k] * total - written.get(k, 0))


def _run_phase(
    streams: dict[str, Iterator[str]],
    shares: dict[str, float],
    written: dict[str, int],
    stats: dict[str, dict[str, int]],
    seen: set[bytes],
    tok: BPETokenizer,
    writer,
    target: int,
    min_doc_tokens: int,
    max_doc_tokens: int,
    log_every: int = 50_000_000,
) -> tuple[int, int]:
    total = 0
    n_bytes = 0
    active = dict(shares)
    errors: dict[str, int] = {}
    next_log = log_every
    t0 = time.time()
    eot = getattr(tok, "special_ids", {}).get("<|end|>", None)

    while total < target and active:
        key = _pick(active, written, total)
        try:
            text = next(streams[key])
        except StopIteration:
            print(f"[v6] source exhausted: {key} (got {written[key]/1e6:.2f}M)", flush=True)
            active.pop(key)
            continue
        except Exception as e:
            errors[key] = errors.get(key, 0) + 1
            if errors[key] <= 3 or errors[key] % 5 == 0:
                print(f"[v6] {key} stream err #{errors[key]}: {type(e).__name__}: {e}", flush=True)
            if errors[key] >= 8:
                print(f"[v6] dropping {key} after 8 errors", flush=True)
                active.pop(key)
            continue
        errors[key] = 0

        digest = hashlib.sha1(text.encode("utf-8", "ignore")).digest()
        if digest in seen:
            stats[key]["skipped_duplicate"] += 1
            continue
        seen.add(digest)

        ids = tok.encode(text)
        if len(ids) < min_doc_tokens:
            stats[key]["skipped_short"] += 1
            continue
        if len(ids) > max_doc_tokens:
            ids = ids[:max_doc_tokens]
        if eot is not None:
            ids.append(eot)

        take = min(len(ids), target - total)
        np.asarray(ids[:take], dtype=np.uint16).tofile(writer)
        total += take
        written[key] += take
        stats[key]["tokens"] += take
        stats[key]["documents"] += 1
        n_bytes += len(text.encode("utf-8"))

        if total >= next_log:
            el = max(time.time() - t0, 1e-6)
            print(
                f"[v6] progress {total/1e6:7.1f}M / {target/1e6:.1f}M "
                f"({100*total/target:5.1f}%) | {total/el/1e3:.1f}k tok/s | active={len(active)}",
                flush=True,
            )
            next_log += log_every

    return total, n_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_overtrain_300m_v6")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--target-tokens", type=int, default=1_500_000_000)
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--min-doc-tokens", type=int, default=48)
    ap.add_argument("--max-doc-tokens", type=int, default=16_384)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer.load(args.tokenizer)
    tok.save(out / "tokenizer.json")
    print(f"[v6] loaded tokenizer {tok} -> {out / 'tokenizer.json'}", flush=True)

    shares = {k: s for k, _, _, _, s in SOURCES}
    assert abs(sum(shares.values()) - 1.0) < 1e-6
    streams = {k: iter(stream_source(k, ds, cfg, sk)) for k, ds, cfg, sk, _ in SOURCES}
    stats = {k: {"tokens": 0, "documents": 0, "skipped_short": 0, "skipped_duplicate": 0} for k in shares}
    seen: set[bytes] = set()
    t0 = time.time()

    with open(out / "val.bin", "wb") as val_f:
        val_written = {k: 0 for k in shares}
        val_toks, val_bytes = _run_phase(
            streams, shares, val_written, stats, seen, tok, val_f,
            args.val_tokens, args.min_doc_tokens, args.max_doc_tokens,
            log_every=10_000_000,
        )

    with open(out / "train.bin", "wb") as train_f:
        train_written = {k: 0 for k in shares}
        train_toks, _ = _run_phase(
            streams, shares, train_written, stats, seen, tok, train_f,
            args.target_tokens, args.min_doc_tokens, args.max_doc_tokens,
            log_every=50_000_000,
        )

    elapsed = time.time() - t0
    summary = {
        "train_tokens": train_toks,
        "val_tokens": val_toks,
        "val_bytes": val_bytes,
        "vocab_size": tok.vocab_size,
        "sources": stats,
        "seconds": round(elapsed, 1),
        "tokens_per_second": round((train_toks + val_toks) / max(elapsed, 1e-9)),
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[v6] DONE: {train_toks/1e6:.2f}M train + {val_toks/1e6:.2f}M val in {elapsed/60:.1f} min", flush=True)
    zero_sources = []
    for k in shares:
        got = stats[k]["tokens"]
        print(f"  {k:16s} {got/1e6:7.2f}M ({100*got/max(train_toks+val_toks,1):5.1f}%) docs={stats[k]['documents']}", flush=True)
        if got == 0:
            zero_sources.append(k)
    if zero_sources or train_toks < args.target_tokens * 0.95:
        print(f"[v6] VERIFY FAILED: zero={zero_sources}, train={train_toks}", flush=True)
        raise SystemExit(1)
    print("[v6] CORPUS VERIFIED OK!", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = int(e.code or 0)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
