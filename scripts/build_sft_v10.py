"""Build SFT v10 (Max-Out 300M diverse multi-turn Q&A + HTML/CSS/JS + Python + Math).

Fixes the exact failure modes seen in SFT v9 testing:
- Cuts CURATED_V7 repeats from 45x -> 6x to stop memorizing/bleeding phrases like "Python Solution!"
- Expands clean multi-turn Q&A dramatically (SmolTalk all + UltraChat-200k + SlimOrca)
  so follow-up questions are actually answered directly instead of giving generic filler.
- Adds real HTML/CSS/JS/TS/SQL/Bash examples from Glaive Code Assistant v3 alongside Python
  sc2-exec-filter so web requests produce clean, valid HTML/CSS/JS without Python bleed.
- Starts fresh from overtrain-v4/best.pt so no v9 45x memorization carries over.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from electron.tokenizer import BPETokenizer
from scripts.build_sft_v7 import CURATED_V7, format_conversation, inject_human_typos, is_clean_text, pack

WEB_KEYWORDS = (
    "html",
    "css",
    "javascript",
    "typescript",
    "react",
    "tailwind",
    "dom ",
    "<!doctype",
    "<div",
    "<button",
    "flexbox",
    "css grid",
    "fetch(",
    "addeventlistener",
    "sql",
    "bash",
    "linux",
    "ubuntu",
)


def looks_like_web_or_cli(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in WEB_KEYWORDS)


def extract_hf_turns(messages: list[dict] | None) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    pu: str | None = None
    for m in messages or []:
        role = (m.get("role") or m.get("from") or "").lower()
        txt = (m.get("content") or m.get("value") or "").strip()
        if role in ("user", "human") and txt:
            pu = txt
        elif role in ("assistant", "gpt") and pu and is_clean_text(txt):
            turns.append((pu, txt))
            pu = None
    return turns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v10")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-smoltalk", type=int, default=20000)
    ap.add_argument("--max-ultrachat", type=int, default=14000)
    ap.add_argument("--max-slimorca", type=int, default=10000)
    ap.add_argument("--max-sc2", type=int, default=12000)
    ap.add_argument("--max-web", type=int, default=8000)
    ap.add_argument("--max-math", type=int, default=6000)
    ap.add_argument("--typo-rate", type=float, default=0.15)
    ap.add_argument("--curated-repeats", type=int, default=6)
    ap.add_argument("--val-examples", type=int, default=1000)
    ap.add_argument("--max-tokens-per-ex", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1010)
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

        # 1. SmolTalk (all) — diverse multi-turn chat, instruction following, Q&A
        try:
            kept = 0
            for ex in load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True):
                turns = extract_hf_turns(ex.get("messages"))
                if not turns:
                    continue
                if rng.random() < args.typo_rate:
                    u0, a0 = turns[0]
                    turns[0] = (inject_human_typos(u0, rng), a0)
                ids, mask = format_conversation(tokenizer, turns)
                if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 6:
                    encoded.append(("smoltalk", ids, mask))
                    kept += 1
                    if kept >= args.max_smoltalk:
                        break
            print(f"[sft-v10] smoltalk(all): {kept}", flush=True)
        except Exception as exc:
            print(f"[sft-v10] smoltalk(all) failed ({exc}); falling back to everyday-conversations", flush=True)
            kept = 0
            for ex in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True):
                turns = extract_hf_turns(ex.get("messages"))
                if not turns:
                    continue
                ids, mask = format_conversation(tokenizer, turns)
                if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 6:
                    encoded.append(("smoltalk_everyday", ids, mask))
                    kept += 1
                    if kept >= min(args.max_smoltalk, 2260):
                        break
            print(f"[sft-v10] smoltalk(everyday): {kept}", flush=True)

        # 2. UltraChat-200k — natural multi-turn follow-up grounding
        try:
            kept = 0
            for ex in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
                turns = extract_hf_turns(ex.get("messages"))
                if len(turns) < 1:
                    continue
                # Keep up to 3 turns so answers fit comfortably in 1024 tokens
                turns = turns[:3]
                ids, mask = format_conversation(tokenizer, turns)
                if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 10:
                    encoded.append(("ultrachat", ids, mask))
                    kept += 1
                    if kept >= args.max_ultrachat:
                        break
            print(f"[sft-v10] ultrachat_200k: {kept}", flush=True)
        except Exception as exc:
            print(f"[sft-v10] ultrachat_200k skipped: {exc}", flush=True)

        # 3. SlimOrca — direct reasoning & grounded factual Q&A
        try:
            kept = 0
            for ex in load_dataset("Open-Orca/SlimOrca", split="train", streaming=True):
                convs = ex.get("conversations") or []
                turns = extract_hf_turns(convs)
                if not turns:
                    continue
                ids, mask = format_conversation(tokenizer, turns)
                if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 6:
                    encoded.append(("slimorca", ids, mask))
                    kept += 1
                    if kept >= args.max_slimorca:
                        break
            print(f"[sft-v10] slimorca: {kept}", flush=True)
        except Exception as exc:
            print(f"[sft-v10] slimorca skipped: {exc}", flush=True)

        # 4. Python execution-filtered coding (sc2-exec-filter)
        kept = 0
        for ex in load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train", streaming=True):
            u = (ex.get("instruction") or "").strip()
            a = (ex.get("response") or "").strip()
            if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
                continue
            if rng.random() < args.typo_rate:
                u = inject_human_typos(u, rng)
            ids, mask = format_conversation(tokenizer, [(u, a)])
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 6:
                encoded.append(("code_python", ids, mask))
                kept += 1
                if kept >= args.max_sc2:
                    break
        print(f"[sft-v10] sc2-exec-filter (python): {kept}", flush=True)

        # 5. HTML / CSS / JS / TS / SQL / Bash coding (glaive-code-assistant-v3)
        try:
            kept = 0
            for ex in load_dataset("glaiveai/glaive-code-assistant-v3", split="train", streaming=True):
                u = (ex.get("question") or "").strip()
                a = (ex.get("answer") or "").strip()
                if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
                    continue
                if not looks_like_web_or_cli(u + " " + a):
                    continue
                ids, mask = format_conversation(tokenizer, [(u, a)])
                if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 10:
                    encoded.append(("code_web_cli", ids, mask))
                    kept += 1
                    if kept >= args.max_web:
                        break
            print(f"[sft-v10] glaive web/cli: {kept}", flush=True)
        except Exception as exc:
            print(f"[sft-v10] glaive web/cli skipped: {exc}", flush=True)

        # 6. Orca-Math — step-by-step arithmetic & reasoning
        kept = 0
        for ex in load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True):
            q = (ex.get("question") or "").strip()
            a = (ex.get("answer") or "").strip()
            if not q or not a or not is_clean_text(a) or len(q) + len(a) > 2200:
                continue
            if rng.random() < args.typo_rate:
                q = inject_human_typos(q, rng)
            ids, mask = format_conversation(tokenizer, [(q, a)])
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 6:
                encoded.append(("math", ids, mask))
                kept += 1
                if kept >= args.max_math:
                    break
        print(f"[sft-v10] orca-math: {kept}", flush=True)

    # 7. Curated identity/Harness/tool-call examples (low repeat: 6x instead of 45x!)
    cur_kept = 0
    for cat, turns in CURATED_V7:
        ids, mask = format_conversation(tokenizer, turns)
        if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
            continue
        for _ in range(args.curated_repeats):
            encoded.append((f"curated:{cat}", ids, mask))
            cur_kept += 1
    print(f"[sft-v10] curated ({args.curated_repeats}x): {cur_kept}", flush=True)

    if args.dry_run:
        print(f"[sft-v10] DRY RUN OK: {len(encoded)} examples, {sum(len(i) for _, i, _ in encoded)} tokens")
        return

    rng.shuffle(encoded)
    val_items = encoded[: args.val_examples]
    train_items = encoded[args.val_examples :]
    stats: dict = {
        "version": "v10",
        "typo_rate": args.typo_rate,
        "curated_repeats": args.curated_repeats,
        "sources": {},
    }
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
        print(
            f"[sft-v10] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens",
            flush=True,
        )
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v10] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
