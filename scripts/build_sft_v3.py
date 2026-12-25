"""Build SFT v3 dataset for Electron-300M: cleaner coding, stronger knowledge, multi-turn follow-ups.

Improvements over v2 (`build_sft_v2.py`):
- Drops `CodeAlpaca-20k` C/noise snippets that leaked `#include <stdio.h>` into casual greetings.
- Adds clean Python & algorithmic coding from `nickrosh/Evol-Instruct-Code-80k-v1` (filtered to
  Python or instructions that explicitly ask for another language) alongside
  `iamtarun/python_code_instructions_18k_alpaca`.
- Filters persona/roleplay identity hijacks out of `smol-magpie-ultra`.
- Adds explicit multi-turn follow-up examples (`now in Java`, `now in JavaScript`, `explain that`,
  `make it handle edge cases`) so the Playground chat history actually works.
- Mixes Electron AI identity + casual greetings cleanly at ~0.7-1.0% (no rescue polish needed).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer

IDENTITY_AND_FOLLOWUP_EXAMPLES: list[list[tuple[str, str]]] = [
    # Casual greetings (kept strictly natural, never code)
    [("hi", "Hi! How can I help you today?")],
    [("hey", "Hey there! What are you working on?")],
    [("hey!", "Hey! How can I help you today?")],
    [("hello", "Hello! How can I help?")],
    [("whatsup?", "Hey! Not much—what can I help you with today?")],
    [("what's up", "All good here! What would you like to build or talk about?")],
    [("how are you?", "I'm doing great, thanks for asking! How are you?")],
    [("good morning", "Good morning! What's on your agenda today?")],
    [("good afternoon", "Good afternoon! How can I help?")],
    [("good evening", "Good evening! How can I help?")],
    [("thanks", "You're welcome! Let me know if you need anything else.")],
    [("thank you", "Happy to help!")],
    [("bye", "Goodbye! Have a great day.")],
    [("ok cool", "Sounds good! Let me know what you want to do next.")],
    # Electron AI identity
    [("who are you?", "I am Electron AI, a compact 300M-parameter language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
    [("what is your name?", "My name is Electron AI.")],
    [("what's your name", "I'm Electron AI!")],
    [("who made you?", "I was created from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
    [("who created you?", "I was built from random initialization by Uchit Chakma (UCDREAMS) as part of the open-source Electron AI project.")],
    [("tell me about yourself", "I'm Electron AI, a lightweight open-weight model trained from scratch for coding, explanations, and everyday chat.")],
    [("are you chatgpt?", "No, I'm Electron AI—a much smaller, custom-trained 300M model designed to run cheaply on everyday hardware.")],
    [("what can you do?", "I can chat with you, explain programming and CS concepts, tell short stories, and help write or convert simple code snippets.")],
    # Multi-turn identity & chat
    [("hi", "Hi! How can I help you today?"), ("who are you?", "I'm Electron AI, created by Uchit Chakma at UCDREAMS.")],
    [("hey", "Hey there! What's up?"), ("what is your name and who made you?", "My name is Electron AI, and I was created from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")],
    [("hey", "Hey there! What's up?"), ("tell me a short joke", "Why do programmers prefer dark mode? Because light attracts bugs!")],
    [("tell me a story", "Once upon a time, a curious young builder wanted to understand how AI worked. Instead of relying only on giant cloud models, she started small—training a tiny model from scratch. After weeks of bugs, broken datasets, and late nights, it finally answered 'Hello!' back, and she knew she could build anything.")],
    # Multi-turn follow-ups (explicitly teaches using prior chat context)
    [
        ("write a hello world program in python", "```python\nprint('Hello, World!')\n```"),
        ("now in java", "```java\npublic class Main {\n    public static void main(String[] args) {\n        System.out.println(\"Hello, World!\");\n    }\n}\n```"),
    ],
    [
        ("write a hello world program in python", "```python\nprint('Hello, World!')\n```"),
        ("now in javascript", "```javascript\nconsole.log('Hello, World!');\n```"),
    ],
    [
        ("write a python function to add two numbers", "```python\ndef add(a, b):\n    return a + b\n```"),
        ("now in javascript", "```javascript\nfunction add(a, b) {\n    return a + b;\n}\n```"),
    ],
    [
        ("write a python function to check if a number is prime", "```python\ndef is_prime(n):\n    if n <= 1:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
        ("explain how it works", "It first returns False for numbers less than or equal to 1. Then it loops from 2 up to the square root of n: if any number divides n evenly, n is not prime. Otherwise, it returns True."),
    ],
    [
        ("write a python function to check if a number is even", "```python\ndef is_even(n):\n    return n % 2 == 0\n```"),
        ("now check if it is odd instead", "```python\ndef is_odd(n):\n    return n % 2 != 0\n```"),
    ],
    [
        ("what is an api?", "An API (Application Programming Interface) is a set of rules that lets two software programs talk to each other. For example, a weather app calls a weather API to fetch today's forecast."),
        ("give a simpler example", "Think of a restaurant waiter: you (the app) tell the waiter (the API) what you want, the waiter takes the order to the kitchen (the server), and brings back your food (the data)."),
    ],
    [
        ("write a python function to reverse a string", "```python\ndef reverse_string(s):\n    return s[::-1]\n```"),
        ("make it handle empty strings cleanly", "```python\ndef reverse_string(s):\n    if not s:\n        return \"\"\n    return s[::-1]\n```"),
    ],
    [
        ("hi", "Hello! What can I help you with?"),
        ("write a python hello world", "```python\nprint('Hello, world!')\n```"),
        ("tell me a story", "A small robot woke up inside an old server room and found a single blinking light. Following it through quiet hallways, the robot discovered a forgotten terminal printing 'Hello, world!' every minute. Smiling in binary, it typed back 'Hi!' and made its first friend."),
    ],
]

BAD_PERSONA_RE = re.compile(
    r"^\s*(?:hi[,!\.]?\s*)?(?:i['’]m|i am|my name is)\s+"
    r"(?!electron|an ai|a helpful|a language|sorry|happy|glad|here|doing|ready)",
    re.IGNORECASE,
)


def is_clean_text(text: str) -> bool:
    s = text.strip()
    if len(s) < 6:
        return False
    if s in ('"""', "'''", "```"):
        return False
    if s.count('"""') % 2 != 0:
        return False
    if s.count("```") % 2 != 0:
        return False
    return True


def is_clean_chat_assistant(text: str) -> bool:
    if not is_clean_text(text):
        return False
    if BAD_PERSONA_RE.search(text):
        return False
    return True


def is_python_or_requested_lang(instruction: str, response: str) -> bool:
    low_r = response.lower()
    low_i = instruction.lower()
    if "#include" in low_r and not any(k in low_i for k in ("c++", "cpp", " in c", "c program", "c language", "c code")):
        return False
    if "public static void main" in low_r and "java" not in low_i:
        return False
    # Strongly prefer Python when unlabeled
    if "```" in low_r:
        if "```python" in low_r or "def " in low_r:
            return True
        for lang in ("javascript", "typescript", "java", "html", "css", "sql", "bash", "php", "c++", "rust", "go"):
            if f"```{lang}" in low_r and lang.split("+")[0] in low_i:
                return True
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


def extract_messages_turns(messages: list[dict], check_persona: bool = False) -> list[tuple[str, str]]:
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
            ok = is_clean_chat_assistant(content) if check_persona else is_clean_text(content)
            if ok:
                turns.append((pending_user, content))
            pending_user = None
    return turns


def load_smoltalk(max_magpie: int, max_oss: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    configs = [
        ("everyday-conversations", 5000, True),
        ("smol-magpie-ultra", max_magpie, True),
        ("self-oss-instruct", max_oss, False),
        ("explore-instruct-rewriting", 6000, False),
    ]
    for config, cap, check_persona in configs:
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True)
            kept = 0
            for ex in ds:
                turns = extract_messages_turns(ex.get("messages") or [], check_persona=check_persona)
                if not turns:
                    continue
                if sum(len(u) + len(a) for u, a in turns) > 3600:
                    continue
                out.append(turns)
                kept += 1
                if kept >= cap:
                    break
            print(f"[sft-v3] smoltalk/{config}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v3] WARN smoltalk/{config} failed: {e}", flush=True)
    return out


def load_code_datasets(max_py: int, max_evol: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    sources = [
        ("iamtarun/python_code_instructions_18k_alpaca", "train", max_py, False),
        ("nickrosh/Evol-Instruct-Code-80k-v1", "train", max_evol, True),
    ]
    for name, split, cap, strict_lang in sources:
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
                if len(user) + len(resp) > 3400:
                    continue
                if strict_lang and not is_python_or_requested_lang(user, resp):
                    continue
                out.append([(user, resp)])
                kept += 1
                if kept >= cap:
                    break
            print(f"[sft-v3] {name}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v3] WARN {name} failed: {e}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v3")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-magpie", type=int, default=42000)
    ap.add_argument("--max-oss", type=int, default=14000)
    ap.add_argument("--max-py", type=int, default=18000)
    ap.add_argument("--max-evol", type=int, default=26000)
    ap.add_argument("--identity-repeats", type=int, default=22)
    ap.add_argument("--val-examples", type=int, default=1000)
    ap.add_argument("--max-tokens-per-ex", type=int, default=960)
    ap.add_argument("--seed", type=int, default=303)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    chat_convs = load_smoltalk(args.max_magpie, args.max_oss)
    code_convs = load_code_datasets(args.max_py, args.max_evol)
    ident_convs = IDENTITY_AND_FOLLOWUP_EXAMPLES * args.identity_repeats

    encoded: list[tuple[str, list[int], list[int]]] = []
    for src, convs in (("smoltalk", chat_convs), ("code", code_convs), ("identity", ident_convs)):
        kept = 0
        for turns in convs:
            ids, mask = format_conversation(tokenizer, turns)
            if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
                continue
            encoded.append((src, ids, mask))
            kept += 1
        print(f"[sft-v3] encoded {src}: {kept} examples", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(encoded)

    assert len(encoded) > args.val_examples + 100, f"too few examples: {len(encoded)}"
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]

    stats: dict = {"version": "v3", "template": "<|user|>...<|end|><|assistant|>...<|end|>", "sources": {}}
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
            f"[sft-v3] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens, "
            f"{mask_arr.sum()/1e6:.2f}M assistant tokens",
            flush=True,
        )

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v3] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
