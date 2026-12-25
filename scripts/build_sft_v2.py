"""Build SFT v2 dataset for Electron-300M: larger, cleaner, balanced, multi-turn.

Improvements over v1 (`build_sft_mix.py`):
- Identity repeated only 2x (avoids over-triggering "I'm Electron AI" on slang).
- Casual greetings separated from self-intro questions for natural replies.
- ~3x larger diverse chat + creative/explanation + multi-language code mix
  (smoltalk + python_code_instructions_18k_alpaca + CodeAlpaca-20k).
- Filters out degenerate responses (unmatched triple quotes, stub outputs).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer

IDENTITY_EXAMPLES: list[list[tuple[str, str]]] = [
    [("hi", "Hi! How can I help you today?")],
    [("hey", "Hey there! What are you working on?")],
    [("hello", "Hello! How can I help?")],
    [("whatsup?", "Hey! Not much—what can I help you with today?")],
    [("what's up", "All good here! What would you like to build or talk about?")],
    [("how are you?", "I'm doing great, thanks for asking! How are you?")],
    [("good morning", "Good morning! What's on your agenda today?")],
    [("good evening", "Good evening! How can I help?")],
    [("thanks", "You're welcome! Let me know if you need anything else.")],
    [("thank you", "Happy to help!")],
    [("bye", "Goodbye! Have a great day.")],
    [("ok cool", "Sounds good! Let me know what you want to do next.")],
    [("who are you?", "I am Electron AI, a compact 300M-parameter language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
    [("what is your name?", "My name is Electron AI.")],
    [("what's your name", "I'm Electron AI!")],
    [("who made you?", "I was created from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
    [("who created you?", "I was built from random initialization by Uchit Chakma (UCDREAMS) as part of the open-source Electron AI project.")],
    [("tell me about yourself", "I'm Electron AI, a lightweight open-weight model trained from scratch for coding, automation, and everyday chat.")],
    [("are you chatgpt?", "No, I'm Electron AI—a much smaller, custom-trained model designed to run cheaply on everyday hardware.")],
    [("what can you do?", "I can chat with you, tell short stories, explain technical ideas, and help write or understand simple code snippets.")],
    [("hi", "Hi! How can I help you today?"), ("who are you?", "I'm Electron AI, created by Uchit Chakma at UCDREAMS.")],
    [("hey", "Hey there! What's up?"), ("tell me a short joke", "Why do programmers prefer dark mode? Because light attracts bugs!")],
    [("tell me a story", "Once upon a time, a curious young builder wanted to understand how AI worked. Instead of just using big cloud models, she started small—training a tiny model from scratch on a single laptop. After weeks of bugs, broken datasets, and late nights, it finally answered 'Hello!' back, and she knew she could build anything.")],
    [("hi", "Hello! What can I help you with?"), ("write a python hello world", "```python\nprint('Hello, world!')\n```")],
    [("hey", "Hey! How's it going?"), ("what is your name?", "I'm Electron AI!")],
    [("hello", "Hi there!"), ("who built you?", "I was created by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
]


def is_clean_text(text: str) -> bool:
    s = text.strip()
    if len(s) < 6:
        return False
    # Reject bare triple quotes or wildly unmatched fences
    if s in ('"""', "'''", "```"):
        return False
    if s.count('"""') % 2 != 0:
        return False
    if s.count("```") % 2 != 0:
        return False
    return True


def format_conversation(tokenizer: BPETokenizer,
                        turns: list[tuple[str, str]]) -> tuple[list[int], list[int]]:
    sp = tokenizer.special_ids
    ids: list[int] = []
    mask: list[int] = []
    for user_msg, asst_msg in turns:
        u = user_msg.strip()
        a = asst_msg.strip()
        if not u or not a or not is_clean_text(a):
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
            if is_clean_text(content):
                turns.append((pending_user, content))
            pending_user = None
    return turns


def load_smoltalk(max_magpie: int, max_oss: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    configs = [
        ("everyday-conversations", 5000),
        ("smol-magpie-ultra", max_magpie),
        ("self-oss-instruct", max_oss),
        ("explore-instruct-rewriting", 6000),
    ]
    for config, cap in configs:
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True)
            kept = 0
            for ex in ds:
                turns = extract_messages_turns(ex.get("messages") or [])
                if not turns:
                    continue
                if sum(len(u) + len(a) for u, a in turns) > 3600:
                    continue
                out.append(turns)
                kept += 1
                if kept >= cap:
                    break
            print(f"[sft-v2] smoltalk/{config}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v2] WARN smoltalk/{config} failed: {e}", flush=True)
    return out


def load_code_datasets(max_py: int, max_alpaca: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    sources = [
        ("iamtarun/python_code_instructions_18k_alpaca", "train", max_py),
        ("sahil2801/CodeAlpaca-20k", "train", max_alpaca),
    ]
    for name, split, cap in sources:
        try:
            ds = load_dataset(name, split=split, streaming=True)
            kept = 0
            for ex in ds:
                inst = (ex.get("instruction") or "").strip()
                inp = (ex.get("input") or "").strip()
                resp = (ex.get("output") or "").strip()
                if not inst or not resp or not is_clean_text(resp):
                    continue
                user = inst if not inp else f"{inst}\n\n{inp}"
                if len(user) + len(resp) > 3200:
                    continue
                out.append([(user, resp)])
                kept += 1
                if kept >= cap:
                    break
            print(f"[sft-v2] {name}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v2] WARN {name} failed: {e}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v2")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-magpie", type=int, default=45000)
    ap.add_argument("--max-oss", type=int, default=12000)
    ap.add_argument("--max-py", type=int, default=18000)
    ap.add_argument("--max-alpaca", type=int, default=16000)
    ap.add_argument("--identity-repeats", type=int, default=2)
    ap.add_argument("--val-examples", type=int, default=1000)
    ap.add_argument("--max-tokens-per-ex", type=int, default=960)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    chat_convs = load_smoltalk(args.max_magpie, args.max_oss)
    code_convs = load_code_datasets(args.max_py, args.max_alpaca)
    ident_convs = IDENTITY_EXAMPLES * args.identity_repeats

    encoded: list[tuple[str, list[int], list[int]]] = []
    for src, convs in (("smoltalk", chat_convs), ("code", code_convs), ("identity", ident_convs)):
        kept = 0
        for turns in convs:
            ids, mask = format_conversation(tokenizer, turns)
            if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
                continue
            encoded.append((src, ids, mask))
            kept += 1
        print(f"[sft-v2] encoded {src}: {kept} examples", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(encoded)

    assert len(encoded) > args.val_examples + 100, f"too few examples: {len(encoded)}"
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]

    stats: dict = {"version": "v2", "template": "<|user|>...<|end|><|assistant|>...<|end|>", "sources": {}}
    for src in ("smoltalk", "code", "identity"):
        stats["sources"][src] = sum(1 for s, _, _ in encoded if s == src)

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
            f"[sft-v2] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens, "
            f"{mask_arr.sum()/1e6:.2f}M assistant tokens",
            flush=True,
        )

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v2] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
