"""Build SFT v12 (Clean overtrain-v4 polish — ZERO UltraChat / SmolTalk-all email poison).

Fixes both v9 (HTML/Python bleed) and v10/v11 ("Hi Emily" / identity loss):
- Drops UltraChat-200k and SmolTalk(all) completely.
- Uses ONLY smoltalk/everyday-conversations (short human greetings & chat).
- Keeps 14k execution-verified Python (sc2-exec-filter) + 4k Orca-Math.
- Adds 4k strictly filtered HTML/CSS/JS examples from glaive-code-assistant-v3
  (requires real code markers and explicitly blocks email templates).
- Uses 55x CURATED_V7 to firmly lock in greetings, Electron identity, ask-back,
  CLI, OWASP, and valid Harness <tool> calls.
- Starts completely fresh from overtrain-v4/best.pt.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from electron.tokenizer import BPETokenizer
from scripts.build_sft_v7 import CURATED_V7, format_conversation, inject_human_typos, is_clean_text, pack

EMAIL_POISON = (
    "dear ",
    "best regards",
    "kind regards",
    "sincerely,",
    "i hope this email",
    "hope you're doing well",
    "hope you are doing well",
    "touch base with you",
    "emily",
    "michael",
)

WEB_CODE_MARKERS = (
    "```html",
    "```css",
    "```javascript",
    "```js",
    "<!doctype",
    "<style",
    "display: flex",
    "display: grid",
)


def is_email_poison(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in EMAIL_POISON)


def is_clean_web_code(u: str, a: str) -> bool:
    if is_email_poison(u) or is_email_poison(a):
        return False
    al = a.lower()
    return any(m in al for m in WEB_CODE_MARKERS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v12")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-sc2", type=int, default=14000)
    ap.add_argument("--max-web", type=int, default=4000)
    ap.add_argument("--max-math", type=int, default=4000)
    ap.add_argument("--max-everyday", type=int, default=2260)
    ap.add_argument("--typo-rate", type=float, default=0.22)
    ap.add_argument("--curated-repeats", type=int, default=55)
    ap.add_argument("--val-examples", type=int, default=800)
    ap.add_argument("--max-tokens-per-ex", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=1212)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    encoded: list[tuple[str, list[int], list[int]]] = []
    from datasets import load_dataset

    # 1. Execution-verified Python (sc2-exec-filter)
    kept = 0
    for ex in load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train", streaming=True):
        u = (ex.get("instruction") or "").strip()
        a = (ex.get("response") or "").strip()
        if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
            continue
        if is_email_poison(u) or is_email_poison(a):
            continue
        if rng.random() < args.typo_rate:
            u = inject_human_typos(u, rng)
        ids, mask = format_conversation(tokenizer, [(u, a)])
        if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 6:
            encoded.append(("code_python", ids, mask))
            kept += 1
            if kept >= args.max_sc2:
                break
    print(f"[sft-v12] sc2-exec-filter (python): {kept}", flush=True)

    # 2. Strictly filtered HTML/CSS/JS examples (zero email templates)
    try:
        kept = 0
        for ex in load_dataset("glaiveai/glaive-code-assistant-v3", split="train", streaming=True):
            u = (ex.get("question") or "").strip()
            a = (ex.get("answer") or "").strip()
            if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
                continue
            if not is_clean_web_code(u, a):
                continue
            ids, mask = format_conversation(tokenizer, [(u, a)])
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 12:
                encoded.append(("code_web", ids, mask))
                kept += 1
                if kept >= args.max_web:
                    break
        print(f"[sft-v12] glaive clean html/css/js: {kept}", flush=True)
    except Exception as exc:
        print(f"[sft-v12] glaive web skipped: {exc}", flush=True)

    # 3. Orca-Math (step-by-step arithmetic)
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
    print(f"[sft-v12] orca-math: {kept}", flush=True)

    # 4. ONLY clean short human multi-turn greetings (everyday-conversations)
    kept = 0
    for ex in load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True):
        turns: list[tuple[str, str]] = []
        pu = None
        for m in ex.get("messages") or []:
            role = (m.get("role") or "").lower()
            txt = (m.get("content") or "").strip()
            if role == "user" and txt:
                pu = txt
            elif role == "assistant" and pu and is_clean_text(txt) and not is_email_poison(txt):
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
    print(f"[sft-v12] everyday-conversations: {kept}", flush=True)

    # 5. Curated identity, greetings, ask-back, HTML, CLI & Harness <tool> calls
    cur_kept = 0
    for cat, turns in CURATED_V7:
        ids, mask = format_conversation(tokenizer, turns)
        if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
            continue
        for _ in range(args.curated_repeats):
            encoded.append((f"curated:{cat}", ids, mask))
            cur_kept += 1
    print(f"[sft-v12] curated ({args.curated_repeats}x): {cur_kept}", flush=True)

    rng.shuffle(encoded)
    val_items = encoded[: args.val_examples]
    train_items = encoded[args.val_examples :]
    stats: dict = {
        "version": "v12",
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
            f"[sft-v12] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens",
            flush=True,
        )
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v12] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
