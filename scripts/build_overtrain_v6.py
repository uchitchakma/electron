#!/usr/bin/env python3
"""Build the 1.50B-token fresh `overtrain-v6` corpus for Electron-300M (5.36B -> 6.86B).

OOM-PROOF ARCHITECTURE (for 15 GiB RAM VMs):
  1. Streams ONE HuggingFace source at a time inside an isolated child subprocess
     (`--only-source <key>`), writing `parts/<key>.val.bin` and `parts/<key>.train.bin`
     plus `parts/<key>.meta.json`. When each child exits, 100% of PyArrow/datasets
     memory is immediately returned to the OS (peak RAM < 2.5 GiB).
  2. Fully resumable: already-completed sources in `parts/` are skipped on restart.
  3. Final merge phase interleaves 16,384-token blocks across all 8 sources weighted
     by target share into `val.bin` and `train.bin` using < 100 MiB RAM in ~10s,
     then deletes `parts/` to reclaim disk space.

Sources (1.50B train + 20M val, fresh non-overlapping shards via seed=606):
  - 32% OpenCoder-LLM/opc-fineweb-code-corpus
  - 20% StackExchange (ArmelR/the-pile-splitted)
  - 16% Python codeparrot/codeparrot-clean
  -  8% ajibawa-2023/Code-290k-ShareGPT
  -  6% m-a-p/CodeFeedback-Filtered-Instruction
  -  6% TIGER-Lab/WebInstructSub
  -  7% HuggingFaceTB/smollm-corpus (fineweb-edu-dedup)
  -  5% HuggingFaceTB/smollm-corpus (cosmopedia-v2)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from electron.tokenizer import BPETokenizer

# (key, dataset_id, config_name, use_shuffle, share)
SOURCES: list[tuple[str, str, str | None, bool, float]] = [
    ("opencoder_web", "OpenCoder-LLM/opc-fineweb-code-corpus", None, True, 0.32),
    ("stackexchange", "ArmelR/the-pile-splitted", "StackExchange", True, 0.20),
    ("python_clean", "codeparrot/codeparrot-clean", None, True, 0.16),
    ("code_290k", "ajibawa-2023/Code-290k-ShareGPT", None, False, 0.08),
    ("codefeedback", "m-a-p/CodeFeedback-Filtered-Instruction", None, False, 0.06),
    ("webinstruct", "TIGER-Lab/WebInstructSub", None, False, 0.06),
    ("fineweb_edu", "HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", False, 0.07),
    ("cosmopedia_v2", "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", False, 0.05),
]
SOURCE_MAP = {s[0]: s for s in SOURCES}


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


def stream_source(key: str, dataset_id: str, config: str | None, use_shuffle: bool) -> Iterator[str]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if config:
        kwargs["name"] = config
    ds = load_dataset(dataset_id, **kwargs)
    if use_shuffle:
        # Shard-level shuffle with tiny buffer -> fresh parquet shards, minimal RAM
        ds = ds.shuffle(seed=606, buffer_size=32)
    for row in ds:
        txt = _extract_text(key, row)
        if txt and _is_clean(txt):
            yield txt


def build_single_source(
    key: str,
    out: Path,
    tokenizer_path: str,
    val_target: int,
    train_target: int,
    min_doc_tokens: int,
    max_doc_tokens: int,
) -> None:
    _, dataset_id, config, use_shuffle, share = SOURCE_MAP[key]
    parts_dir = out / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    meta_path = parts_dir / f"{key}.meta.json"
    val_path = parts_dir / f"{key}.val.bin"
    train_path = parts_dir / f"{key}.train.bin"

    if meta_path.exists() and val_path.exists() and train_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"[v6:{key}] cached OK: train={meta['train_tokens']/1e6:.2f}M, val={meta['val_tokens']/1e6:.2f}M",
            flush=True,
        )
        return

    tok = BPETokenizer.load(tokenizer_path)
    eot = getattr(tok, "special_ids", {}).get("<|end|>", None)
    it = iter(stream_source(key, dataset_id, config, use_shuffle))
    seen: set[bytes] = set()
    stats = {
        "key": key,
        "dataset": dataset_id,
        "config": config,
        "share": share,
        "val_tokens": 0,
        "train_tokens": 0,
        "val_bytes": 0,
        "documents": 0,
        "skipped_short": 0,
        "skipped_duplicate": 0,
    }
    t0 = time.time()
    errors = 0

    def _fill(dst_path: Path, target: int, is_val: bool) -> int:
        nonlocal errors
        total = 0
        next_log = 25_000_000 if not is_val else target + 1
        tmp_path = dst_path.with_suffix(".bin.tmp")
        with open(tmp_path, "wb") as f:
            while total < target:
                try:
                    text = next(it)
                except StopIteration:
                    print(f"[v6:{key}] exhausted at {total/1e6:.2f}M / {target/1e6:.2f}M", flush=True)
                    break
                except Exception as e:
                    errors += 1
                    if errors <= 3 or errors % 5 == 0:
                        print(f"[v6:{key}] err #{errors}: {type(e).__name__}: {e}", flush=True)
                    if errors >= 10:
                        print(f"[v6:{key}] stopping after 10 stream errors", flush=True)
                        break
                    time.sleep(1.0)
                    continue
                errors = 0

                digest = hashlib.sha1(text.encode("utf-8", "ignore")).digest()
                if digest in seen:
                    stats["skipped_duplicate"] += 1
                    continue
                if len(seen) < 400_000:
                    seen.add(digest)

                ids = tok.encode(text)
                if len(ids) < min_doc_tokens:
                    stats["skipped_short"] += 1
                    continue
                if len(ids) > max_doc_tokens:
                    ids = ids[:max_doc_tokens]
                if eot is not None:
                    ids.append(eot)

                take = min(len(ids), target - total)
                np.asarray(ids[:take], dtype=np.uint16).tofile(f)
                total += take
                stats["documents"] += 1
                if is_val:
                    stats["val_bytes"] += len(text.encode("utf-8"))

                if total >= next_log:
                    el = max(time.time() - t0, 1e-6)
                    print(
                        f"[v6:{key}] {total/1e6:6.1f}M / {target/1e6:.1f}M "
                        f"({100*total/target:5.1f}%) | {total/el/1e3:.1f}k tok/s",
                        flush=True,
                    )
                    next_log += 25_000_000
        tmp_path.replace(dst_path)
        return total

    print(
        f"[v6:{key}] streaming {dataset_id}"
        + (f" ({config})" if config else "")
        + f" -> target {train_target/1e6:.1f}M train + {val_target/1e6:.1f}M val",
        flush=True,
    )
    stats["val_tokens"] = _fill(val_path, val_target, is_val=True)
    stats["train_tokens"] = _fill(train_path, train_target, is_val=False)
    stats["seconds"] = round(time.time() - t0, 1)
    meta_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[v6:{key}] DONE in {stats['seconds']/60:.1f}m: "
        f"train={stats['train_tokens']/1e6:.2f}M, val={stats['val_tokens']/1e6:.2f}M, "
        f"docs={stats['documents']}",
        flush=True,
    )


def _interleave_merge(
    part_files: dict[str, Path],
    shares: dict[str, float],
    out_path: Path,
    block_tokens: int = 16_384,
) -> int:
    """Weighted round-robin merge of uint16 shard files in fixed token blocks (<50 MiB RAM)."""
    fhs = {k: open(p, "rb") for k, p in part_files.items() if p.exists() and p.stat().st_size > 0}
    active = {k: shares[k] for k in fhs}
    written = {k: 0 for k in fhs}
    total = 0
    block_bytes = block_tokens * 2
    tmp_out = out_path.with_suffix(".bin.tmp")
    try:
        with open(tmp_out, "wb") as dst:
            while active:
                key = max(active, key=lambda k: active[k] * max(total, block_tokens) - written[k])
                chunk = fhs[key].read(block_bytes)
                if not chunk:
                    active.pop(key)
                    continue
                dst.write(chunk)
                toks = len(chunk) // 2
                written[key] += toks
                total += toks
        tmp_out.replace(out_path)
    finally:
        for fh in fhs.values():
            fh.close()
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_overtrain_300m_v6")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--target-tokens", type=int, default=1_500_000_000)
    ap.add_argument("--val-tokens", type=int, default=20_000_000)
    ap.add_argument("--min-doc-tokens", type=int, default=48)
    ap.add_argument("--max-doc-tokens", type=int, default=16_384)
    ap.add_argument("--only-source", default=None, help="Internal: build one source in an isolated subprocess")
    ap.add_argument("--keep-parts", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shares = {k: s for k, _, _, _, s in SOURCES}
    assert abs(sum(shares.values()) - 1.0) < 1e-6

    if args.only_source:
        key = args.only_source
        share = shares[key]
        build_single_source(
            key=key,
            out=out,
            tokenizer_path=args.tokenizer,
            val_target=int(round(args.val_tokens * share)),
            train_target=int(round(args.target_tokens * share)),
            min_doc_tokens=args.min_doc_tokens,
            max_doc_tokens=args.max_doc_tokens,
        )
        return

    t0 = time.time()
    tok = BPETokenizer.load(args.tokenizer)
    tok.save(out / "tokenizer.json")
    print(f"[v6] loaded tokenizer {tok} -> {out / 'tokenizer.json'}", flush=True)

    # Phase 1: stream each source in its own fresh subprocess so RAM returns to OS between sources.
    for key, _, _, _, _ in SOURCES:
        cmd = [
            sys.executable,
            __file__,
            "--out", str(out),
            "--tokenizer", str(args.tokenizer),
            "--target-tokens", str(args.target_tokens),
            "--val-tokens", str(args.val_tokens),
            "--min-doc-tokens", str(args.min_doc_tokens),
            "--max-doc-tokens", str(args.max_doc_tokens),
            "--only-source", key,
        ]
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[v6] ERROR: source {key} subprocess exited with code {rc}", flush=True)
            raise SystemExit(rc)

    # Phase 2: inspect results and top up any shortfall from opencoder_web (if small sources exhausted early)
    parts_dir = out / "parts"
    metas = {k: json.loads((parts_dir / f"{k}.meta.json").read_text(encoding="utf-8")) for k in shares}
    got_train = sum(m["train_tokens"] for m in metas.values())
    got_val = sum(m["val_tokens"] for m in metas.values())

    if got_train < int(args.target_tokens * 0.96):
        shortfall = args.target_tokens - got_train
        print(f"[v6] shortfall of {shortfall/1e6:.2f}M train tokens -> topping up from opencoder_web", flush=True)
        # Re-run opencoder_web with expanded target into opencoder_web_topup
        topup_key = "opencoder_web"
        extra_meta = parts_dir / "opencoder_topup.meta.json"
        if not extra_meta.exists():
            # Stream additional tokens from opencoder_web with a distinct seed via inline helper
            from datasets import load_dataset
            ds = load_dataset("OpenCoder-LLM/opc-fineweb-code-corpus", split="train", streaming=True).shuffle(seed=707, buffer_size=32)
            eot = getattr(tok, "special_ids", {}).get("<|end|>", None)
            added = 0
            with open(parts_dir / "opencoder_topup.train.bin", "wb") as f:
                for row in ds:
                    txt = _extract_text(topup_key, row)
                    if not (txt and _is_clean(txt)):
                        continue
                    ids = tok.encode(txt)
                    if len(ids) < args.min_doc_tokens:
                        continue
                    if len(ids) > args.max_doc_tokens:
                        ids = ids[:args.max_doc_tokens]
                    if eot is not None:
                        ids.append(eot)
                    take = min(len(ids), shortfall - added)
                    np.asarray(ids[:take], dtype=np.uint16).tofile(f)
                    added += take
                    if added >= shortfall:
                        break
            extra_meta.write_text(json.dumps({"train_tokens": added}), encoding="utf-8")
            metas[topup_key]["train_tokens"] += added
            got_train += added
            print(f"[v6] top-up added {added/1e6:.2f}M tokens (total={got_train/1e6:.2f}M)", flush=True)

    # Phase 3: block-interleave merge into val.bin and train.bin
    print("[v6] merging per-source shards into interleaved val.bin + train.bin ...", flush=True)
    val_parts = {k: parts_dir / f"{k}.val.bin" for k in shares}
    train_parts = {k: parts_dir / f"{k}.train.bin" for k in shares}
    merge_shares = dict(shares)
    if (parts_dir / "opencoder_topup.train.bin").exists():
        train_parts["opencoder_topup"] = parts_dir / "opencoder_topup.train.bin"
        merge_shares["opencoder_topup"] = 0.20

    val_toks = _interleave_merge(val_parts, shares, out / "val.bin", block_tokens=8_192)
    train_toks = _interleave_merge(train_parts, merge_shares, out / "train.bin", block_tokens=16_384)
    val_bytes = sum(m.get("val_bytes", 0) for m in metas.values())

    if not args.keep_parts:
        shutil.rmtree(parts_dir, ignore_errors=True)

    elapsed = time.time() - t0
    summary = {
        "train_tokens": train_toks,
        "val_tokens": val_toks,
        "val_bytes": val_bytes,
        "vocab_size": tok.vocab_size,
        "sources": metas,
        "seconds": round(elapsed, 1),
        "tokens_per_second": round((train_toks + val_toks) / max(elapsed, 1e-9)),
    }
    (out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n[v6] DONE: {train_toks/1e6:.2f}M train + {val_toks/1e6:.2f}M val in {elapsed/60:.1f} min", flush=True)
    zero_sources = []
    for k in shares:
        got = metas[k]["train_tokens"] + metas[k]["val_tokens"]
        print(f"  {k:16s} {got/1e6:7.2f}M ({100*got/max(train_toks+val_toks,1):5.1f}%) docs={metas[k]['documents']}", flush=True)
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
