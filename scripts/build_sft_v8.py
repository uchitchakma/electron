"""Build SFT v8 (Stage-2 Surgical Polish on top of broad SFT v7 + 3.23B overtrain-v2 base).

Balances:
- 12k sc2-exec-filter (real execution-filtered Python, 25% typo-augmented)
- 4k orca-math (25% typo-augmented)
- 2.26k everyday-conversations (clean human chat)
- 45x CURATED_V7 (~12.5% of the polish mix) to lock in identity, typo recovery,
  ask-back, Ubuntu/CLI, OWASP SQLi/XSS, HTML/CSS/JS apps, and Harness <tool> calls
  WITHOUT training on any held-out coding benchmark problem.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer
from scripts.build_sft_v7 import CURATED_V7, format_conversation, inject_human_typos, is_clean_text, pack


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v8")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-sc2", type=int, default=12000)
    ap.add_argument("--max-math", type=int, default=4000)
    ap.add_argument("--max-everyday", type=int, default=2260)
    ap.add_argument("--typo-rate", type=float, default=0.25)
    ap.add_argument("--curated-repeats", type=int, default=45)
    ap.add_argument("--val-examples", type=int, default=800)
    ap.add_argument("--max-tokens-per-ex", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=808)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    encoded: list[tuple[str, list[int], list[int]]] = []
    if not args.dry_run:
        from datasets import load_dataset

        kept = 0
        for ex in load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train", streaming=True):
            u = (ex.get("instruction") or "").strip()
            a = (ex.get("response") or "").strip()
            if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
                continue
            if rng.random() < args.typo_rate:
                u = inject_human_typos(u, rng)
            ids, mask = format_conversation(tokenizer, [(u, a)])
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 3:
                encoded.append(("code_exec", ids, mask))
                kept += 1
                if kept >= args.max_sc2:
                    break
        print(f"[sft-v8] sc2-exec-filter: {kept}", flush=True)

        kept = 0
        for ex in load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True):
            q = (ex.get("question") or "").strip()
            a = (ex.get("answer") or "").strip()
            if not q or not a or not is_clean_text(a) or len(q) + len(a) > 2200:
                continue
            if rng.random() < args.typo_rate:
                q = inject_human_typos(q, rng)
            ids, mask = format_conversation(tokenizer, [(q, a)])
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 3:
                encoded.append(("math", ids, mask))
                kept += 1
                if kept >= args.max_math:
                    break
        print(f"[sft-v8] orca-math: {kept}", flush=True)

        kept = 0
        for ex in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True):
            turns: list[tuple[str, str]] = []
            pu = None
            for m in ex.get("messages") or []:
                role = (m.get("role") or "").lower()
                txt = (m.get("content") or "").strip()
                if role == "user" and txt:
                    pu = txt
                elif role == "assistant" and pu and is_clean_text(txt):
                    turns.append((pu, txt))
                    pu = None
            if not turns:
                continue
            ids, mask = format_conversation(tokenizer, turns)
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 3:
                encoded.append(("everyday", ids, mask))
                kept += 1
                if kept >= args.max_everyday:
                    break
        print(f"[sft-v8] everyday-conversations: {kept}", flush=True)

    cur_kept = 0
    for cat, turns in CURATED_V7:
        ids, mask = format_conversation(tokenizer, turns)
        if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
            continue
        for _ in range(args.curated_repeats):
            encoded.append((f"curated:{cat}", ids, mask))
            cur_kept += 1
    print(f"[sft-v8] curated: {cur_kept}", flush=True)

    if args.dry_run:
        print(f"[sft-v8] DRY RUN OK: {len(encoded)} examples, {sum(len(i) for _, i, _ in encoded)} tokens")
        return

    rng.shuffle(encoded)
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]
    stats: dict = {"version": "v8", "typo_rate": args.typo_rate, "curated_repeats": args.curated_repeats, "sources": {}}
    for src, _, _ in encoded:
        stats["sources"][src] = stats["sources"].get(src, 0) + 1
    for name, part in (("train", train_items), ("val", val_items)):
        ids_arr, mask_arr = pack([(ids, mask) for _, ids, mask in part])
        ids_arr.tofile(out / f"{name}.bin")
        mask_arr.tofile(out / f"{name}_mask.bin")
        stats[name] = {
            "examples": len(part),
            "tokens": int(len(ids_arr)),
            "assistant_tokens": int(mask_arr.sum()),
        }
        print(f"[sft-v8] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v8] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
