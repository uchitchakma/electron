"""Build a multi-turn SFT dataset mixing identity, casual chat, and Python code.

Uses the exact same template and assistant-only mask as `build_sft.py` /
`serve_tiny.py`:

    <|user|> ... <|end|><|assistant|> ... <|end|>

Outputs `train.bin`, `train_mask.bin`, `val.bin`, `val_mask.bin`,
`tokenizer.json`, and `stats.json` compatible with `MaskedTokenDataset` and
`electron.train`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer

IDENTITY_EXAMPLES: list[list[tuple[str, str]]] = [
    [("hi", "Hi! I'm Electron AI. How can I help you today?")],
    [("hey", "Hey! I'm Electron AI. What are we working on today?")],
    [("hello", "Hello! I'm Electron AI, a compact assistant built for coding and automation. How can I help?")],
    [("hi there", "Hi there! I'm Electron AI. Ask me anything about coding, tech, or your project.")],
    [("hey there", "Hey! Good to hear from you. What can I help you with?")],
    [("good morning", "Good morning! How can I help you today?")],
    [("good evening", "Good evening! What would you like to work on?")],
    [("how are you", "I'm doing great and ready to help! How are you doing?")],
    [("how are you doing?", "I'm doing well, thanks for asking! What can I help you with today?")],
    [("what's up", "Not much—just ready to help you code, debug, or brainstorm. What's on your mind?")],
    [("who are you?", "I am Electron AI, a compact language model trained from scratch for lightweight local coding and automation.")],
    [("who are you", "I'm Electron AI, a small open-weight assistant created by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
    [("what is your name?", "My name is Electron AI.")],
    [("what's your name", "I'm Electron AI!")],
    [("tell me about yourself", "I'm Electron AI, a 300M-parameter language model built from scratch to run cheaply on everyday hardware and help with coding, automation, and everyday questions.")],
    [("who made you?", "I was created by Uchit Chakma (UCDREAMS TECHNOLOGIES LLP) as part of the Electron AI project.")],
    [("who created you", "I was built from scratch by Uchit Chakma at UCDREAMS.")],
    [("what can you do?", "I can chat with you, explain programming concepts, write and review Python code, and help break down technical tasks step by step.")],
    [("are you chatgpt?", "No, I'm Electron AI—a much smaller, custom-trained model designed to run locally and cheaply.")],
    [("thanks", "You're welcome! Let me know if you need anything else.")],
    [("thank you", "Happy to help! Anything else I can do for you?")],
    [("bye", "Goodbye! Come back anytime you need help.")],
    [("see you later", "See you later! Have a great day.")],
    [("ok cool", "Sounds good! Let me know what you'd like to do next.")],
    [("hi", "Hi! How are you doing today?"), ("I'm good, who are you?", "Glad to hear that! I'm Electron AI, a lightweight coding and automation assistant. What can I help you build?")],
    [("hey", "Hey! How can I help?"), ("what is your name?", "I'm Electron AI! Nice to meet you.")],
    [("hello", "Hello! What can I do for you?"), ("can you write python?", "Yes, I can help write, debug, and explain Python code. Give me a problem or function you need!")],
    [("hi", "Hi there! I'm Electron AI."), ("what should I build first?", "Start with a small project you'll actually use—like a simple automation script, a CLI tool, or a clean web page. Tell me your idea and we can break it into steps.")],
]


def format_conversation(tokenizer: BPETokenizer,
                        turns: list[tuple[str, str]]) -> tuple[list[int], list[int]]:
    """Format a multi-turn conversation as token ids + assistant-only mask."""
    sp = tokenizer.special_ids
    ids: list[int] = []
    mask: list[int] = []
    for user_msg, asst_msg in turns:
        u = user_msg.strip()
        a = asst_msg.strip()
        if not u or not a:
            continue
        prompt = [sp["<|user|>"]] + tokenizer.encode(u) + [sp["<|end|>"], sp["<|assistant|>"]]
        resp = tokenizer.encode(a) + [sp["<|end|>"]]
        ids.extend(prompt + resp)
        mask.extend([0] * len(prompt) + [1] * len(resp))
    return ids, mask


def pack(examples: list[tuple[list[int], list[int]]]) -> tuple[np.ndarray, np.ndarray]:
    ids: list[int] = []
    mask: list[int] = []
    for ex_ids, ex_mask in examples:
        ids.extend(ex_ids)
        mask.extend(ex_mask)
    return np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8)


def extract_messages_turns(messages: list[dict]) -> list[tuple[str, str]]:
    """Convert HuggingFace `messages` list ({role, content}) to (user, assistant) pairs."""
    turns: list[tuple[str, str]] = []
    pending_user: str | None = None
    for m in messages:
        role = (m.get("role") or m.get("from") or "").lower()
        content = (m.get("content") or m.get("value") or "").strip()
        if not content:
            continue
        if role in ("user", "human"):
            pending_user = content
        elif role in ("assistant", "gpt") and pending_user is not None:
            turns.append((pending_user, content))
            pending_user = None
    return turns


def load_smoltalk(max_examples: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    # Everyday casual multi-turn conversations first (greetings, small talk, Q&A)
    for config in ("everyday-conversations", "smol-magpie-ultra", "self-oss-instruct"):
        if len(out) >= max_examples:
            break
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True)
            cap = 3000 if config == "everyday-conversations" else max_examples - len(out)
            kept = 0
            for ex in ds:
                msgs = ex.get("messages") or []
                turns = extract_messages_turns(msgs)
                if not turns:
                    continue
                # Skip overly long conversations that blow past 1024 context
                if sum(len(u) + len(a) for u, a in turns) > 3500:
                    continue
                out.append(turns)
                kept += 1
                if kept >= cap or len(out) >= max_examples:
                    break
            print(f"[sft-mix] smoltalk/{config}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-mix] WARN smoltalk/{config} failed: {e}", flush=True)
    return out


def load_code_instructions(max_examples: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    candidates = [
        ("iamtarun/python_code_instructions_18k_alpaca", "train"),
        ("sahil2801/CodeAlpaca-20k", "train"),
    ]
    for name, split in candidates:
        if len(out) >= max_examples:
            break
        try:
            ds = load_dataset(name, split=split, streaming=True)
            kept = 0
            for ex in ds:
                inst = (ex.get("instruction") or "").strip()
                inp = (ex.get("input") or "").strip()
                resp = (ex.get("output") or "").strip()
                if not inst or not resp:
                    continue
                user = inst if not inp else f"{inst}\n\n{inp}"
                if len(user) + len(resp) > 3200:
                    continue
                out.append([(user, resp)])
                kept += 1
                if len(out) >= max_examples:
                    break
            print(f"[sft-mix] {name}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-mix] WARN {name} failed: {e}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-chat", type=int, default=18000)
    ap.add_argument("--max-code", type=int, default=14000)
    ap.add_argument("--identity-repeats", type=int, default=8)
    ap.add_argument("--val-examples", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens-per-ex", type=int, default=960)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    chat_convs = load_smoltalk(args.max_chat)
    code_convs = load_code_instructions(args.max_code)
    ident_convs = IDENTITY_EXAMPLES * args.identity_repeats

    all_sources = [
        ("smoltalk", chat_convs),
        ("code", code_convs),
        ("identity", ident_convs),
    ]

    encoded: list[tuple[str, list[int], list[int]]] = []
    for src, convs in all_sources:
        kept = 0
        for turns in convs:
            ids, mask = format_conversation(tokenizer, turns)
            if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
                continue
            encoded.append((src, ids, mask))
            kept += 1
        print(f"[sft-mix] encoded {src}: {kept} examples", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(encoded)

    assert len(encoded) > args.val_examples + 50, f"too few examples: {len(encoded)}"
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]

    stats: dict = {"template": "<|user|>...<|end|><|assistant|>...<|end|>", "sources": {}}
    for src in ("smoltalk", "code", "identity"):
        stats["sources"][src] = sum(1 for s, _, _ in encoded if s == src)

    for name, part in (("train", train_items), ("val", val_items)):
        pairs = [(ids, mask) for _, ids, mask in part]
        ids_arr, mask_arr = pack(pairs)
        ids_arr.tofile(out / f"{name}.bin")
        mask_arr.tofile(out / f"{name}_mask.bin")
        stats[name] = {
            "examples": len(part),
            "tokens": int(len(ids_arr)),
            "assistant_tokens": int(mask_arr.sum()),
        }
        print(
            f"[sft-mix] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens, "
            f"{mask_arr.sum()/1e6:.2f}M assistant tokens",
            flush=True,
        )

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-mix] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
