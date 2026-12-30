#!/usr/bin/env python3
"""Build the focused 1B-token `overtrain-v5` corpus for Electron-300M.

Purpose-built for real coding, web development, server/SSH/Linux ops, and
multi-step technical reasoning:
  - 25% OpenCoder-LLM/opc-fineweb-code-corpus (code docs, web/Linux/DevOps guides)
  - 16% StackExchange (ServerFault, Unix/Linux, StackOverflow, SuperUser Q&A)
  - 16% Python (codeparrot-clean)
  - 33% Multi-language clean source from bigcode/the-stack-smol-xl
        (JavaScript 8%, HTML 7%, CSS 5%, TypeScript 4%, PHP 3%, Shell 2.5%,
         SQL 2.5%, Dockerfile 1%) — filtered to remove minified bundles
  - 10% Educational English (fineweb-edu-dedup 6% + cosmopedia-v2 4%)

Reuses the existing 32k `overtrain-v4` tokenizer (uint16 flat `.bin` files).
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

# (key, dataset_id, config_name, data_dir, share)
SOURCES: list[tuple[str, str, str | None, str | None, float]] = [
    ("opencoder_web", "OpenCoder-LLM/opc-fineweb-code-corpus", None, None, 0.25),
    ("stackexchange", "ArmelR/the-pile-splitted", "StackExchange", None, 0.16),
    ("python_clean", "codeparrot/codeparrot-clean", None, None, 0.16),
    ("stack_js", "bigcode/the-stack-smol-xl", None, "data/javascript", 0.08),
    ("stack_html", "bigcode/the-stack-smol-xl", None, "data/html", 0.07),
    ("stack_css", "bigcode/the-stack-smol-xl", None, "data/css", 0.05),
    ("stack_ts", "bigcode/the-stack-smol-xl", None, "data/typescript", 0.04),
    ("stack_php", "bigcode/the-stack-smol-xl", None, "data/php", 0.03),
    ("stack_shell", "bigcode/the-stack-smol-xl", None, "data/shell", 0.025),
    ("stack_sql", "bigcode/the-stack-smol-xl", None, "data/sql", 0.025),
    ("stack_docker", "bigcode/the-stack-smol-xl", None, "data/dockerfile", 0.01),
    ("fineweb_edu", "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", None, 0.06),
    ("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", None, 0.04),
]

TEXT_FIELDS = ("content", "text", "code")


def _is_clean_code_row(row: dict[str, Any], is_stack: bool) -> bool:
    if is_stack:
        avg_ll = row.get("avg_line_length")
        max_ll = row.get("max_line_length")
        alpha = row.get("alphanum_fraction")
        if isinstance(avg_ll, (int, float)) and avg_ll > 130:
            return False
        if isinstance(max_ll, (int, float)) and max_ll > 900:
            return False
        if isinstance(alpha, (int, float)) and alpha < 0.25:
            return False
    return True


def _is_clean_text(text: str) -> bool:
    if len(text) < 120:
        return False
    lines = text.splitlines()
    if not lines:
        return False
    # Reject minified single-line JS/CSS/HTML blobs or base64 walls
    if max(len(ln) for ln in lines[:40]) > 1500:
        return False
    if "data:image/" in text[:2000] and ";base64," in text[:2000]:
        return False
    return True


def stream_source(dataset_id: str, config: str | None, data_dir: str | None) -> Iterator[str]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if config:
        kwargs["name"] = config
    if data_dir:
        kwargs["data_dir"] = data_dir
    ds = load_dataset(dataset_id, **kwargs)
    is_stack = dataset_id == "bigcode/the-stack-smol-xl"
    for row in ds:
        if not _is_clean_code_row(row, is_stack):
            continue
        text = None
        for f in TEXT_FIELDS:
            v = row.get(f)
            if isinstance(v, str) and v.strip():
                text = v
                break
        if text and _is_clean_text(text):
            yield text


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
    log_every: int = 25_000_000,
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
            print(f"[v5] source exhausted: {key} (got {written[key]/1e6:.2f}M)", flush=True)
            active.pop(key)
            continue
        except Exception as e:
            errors[key] = errors.get(key, 0) + 1
            if errors[key] <= 3 or errors[key] % 5 == 0:
                print(f"[v5] {key} stream err #{errors[key]}: {type(e).__name__}: {e}", flush=True)
            if errors[key] >= 8:
                print(f"[v5] dropping {key} after 8 errors", flush=True)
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
                f"[v5] progress {total/1e6:6.1f}M / {target/1e6:.1f}M "
                f"({100*total/target:5.1f}%) | {total/el/1e3:.1f}k tok/s | active={len(active)}",
                flush=True,
            )
            next_log += log_every

    return total, n_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_overtrain_300m_v5")
    ap.add_argument("--tokenizer", required=True, help="Path to existing overtrain-v4 tokenizer.json")
    ap.add_argument("--target-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--min-doc-tokens", type=int, default=48)
    ap.add_argument("--max-doc-tokens", type=int, default=16_384)
    ap.add_argument("--smoke", action="store_true", help="Quick 1M train / 100k val verification")
    args = ap.parse_args()

    if args.smoke:
        args.target_tokens = 1_000_000
        args.val_tokens = 100_000

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer.load(args.tokenizer)
    assert tok.vocab_size < 65536
    tok.save(out / "tokenizer.json")
    print(f"[v5] loaded tokenizer {tok} -> {out / 'tokenizer.json'}", flush=True)

    shares = {k: s for k, _, _, _, s in SOURCES}
    assert abs(sum(shares.values()) - 1.0) < 1e-6, f"shares sum {sum(shares.values())} != 1.0"
    streams = {k: iter(stream_source(ds, cfg, ddir)) for k, ds, cfg, ddir, _ in SOURCES}
    stats = {
        k: {"tokens": 0, "documents": 0, "skipped_short": 0, "skipped_duplicate": 0}
        for k in shares
    }
    seen: set[bytes] = set()
    t0 = time.time()

    with open(out / "val.bin", "wb") as val_f:
        val_written = {k: 0 for k in shares}
        val_toks, val_bytes = _run_phase(
            streams, shares, val_written, stats, seen, tok, val_f,
            args.val_tokens, args.min_doc_tokens, args.max_doc_tokens,
            log_every=max(args.val_tokens // 2, 50_000),
        )

    with open(out / "train.bin", "wb") as train_f:
        train_written = {k: 0 for k in shares}
        train_toks, _ = _run_phase(
            streams, shares, train_written, stats, seen, tok, train_f,
            args.target_tokens, args.min_doc_tokens, args.max_doc_tokens,
            log_every=max(args.target_tokens // 20, 200_000),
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

    print(f"\n[v5] DONE: {train_toks/1e6:.2f}M train + {val_toks/1e6:.2f}M val in {elapsed/60:.1f} min", flush=True)
    warnings = []
    zero_sources = []
    for k, share in shares.items():
        got = stats[k]["tokens"]
        exp = (args.target_tokens + args.val_tokens) * share
        print(f"  {k:16s} {got/1e6:7.2f}M ({100*got/max(train_toks+val_toks,1):5.1f}%) docs={stats[k]['documents']}", flush=True)
        if got == 0:
            zero_sources.append(k)
        elif got < exp * 0.5:
            warnings.append(f"{k}: got {got/1e6:.2f}M vs expected {exp/1e6:.2f}M")

    if zero_sources:
        print("[v5] VERIFY FAILED (empty sources):", zero_sources, flush=True)
        raise SystemExit(1)
    if warnings:
        print("[v5] WARNING (filtered subsets exhausted early, redistributed cleanly):", warnings, flush=True)
    if train_toks < args.target_tokens * 0.95:
        print(f"[v5] VERIFY FAILED: only {train_toks/1e6:.1f}M / {args.target_tokens/1e6:.1f}M train tokens", flush=True)
        raise SystemExit(1)
    print("[v5] CORPUS VERIFIED OK!", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = int(e.code or 0)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
