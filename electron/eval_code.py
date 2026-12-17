"""Mini code benchmark for Electron-Coder (honest, small, reproducible).

Runs a fixed set of 12 Python tasks, extracts the first code block, executes it
against unit tests in a subprocess with a timeout, and reports pass@1.

Backends:
  --backend hf     --model runs/coder-sft/merged          (transformers, GPU/CPU)
  --backend llama  --model electron-coder-1.7b-Q4_K_M.gguf (llama-cpp-python)

Example:
  python -m electron.eval_code --backend hf --model runs/coder-sft/merged
  python -m electron.eval_code --backend llama --model deploy/electron-coder-1.7b-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

TASKS = [
    {
        "name": "is_prime",
        "prompt": "Write a Python function `is_prime(n: int) -> bool` that returns True if n is a prime number, else False. Return only the function code.",
        "tests": "assert is_prime(2) and is_prime(3) and is_prime(97)\nassert not is_prime(1) and not is_prime(0) and not is_prime(100)\nassert not is_prime(-7)",
    },
    {
        "name": "factorial",
        "prompt": "Write a Python function `factorial(n: int) -> int` returning n! iteratively. Return only the function code.",
        "tests": "assert factorial(0) == 1\nassert factorial(5) == 120\nassert factorial(10) == 3628800",
    },
    {
        "name": "reverse_words",
        "prompt": "Write a Python function `reverse_words(s: str) -> str` that reverses the order of words in a sentence, keeping single spaces. Return only the function code.",
        "tests": "assert reverse_words('hello world') == 'world hello'\nassert reverse_words('a b c') == 'c b a'\nassert reverse_words('') == ''",
    },
    {
        "name": "count_vowels",
        "prompt": "Write a Python function `count_vowels(s: str) -> int` that counts vowels aeiou (case-insensitive). Return only the function code.",
        "tests": "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('xyz') == 0",
    },
    {
        "name": "fibonacci",
        "prompt": "Write a Python function `fib(n: int) -> int` returning the n-th Fibonacci number with fib(0)=0, fib(1)=1, using O(n) time. Return only the function code.",
        "tests": "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nassert fib(20) == 6765",
    },
    {
        "name": "binary_search",
        "prompt": "Write a Python function `binary_search(arr: list[int], target: int) -> int` returning the index of target in a sorted list, or -1. Return only the function code.",
        "tests": "assert binary_search([1,3,5,7], 5) == 2\nassert binary_search([1,3,5,7], 4) == -1\nassert binary_search([], 1) == -1",
    },
    {
        "name": "flatten",
        "prompt": "Write a Python function `flatten(lst)` that flattens arbitrarily nested lists. Return only the function code.",
        "tests": "assert flatten([1,[2,[3,4]],5]) == [1,2,3,4,5]\nassert flatten([]) == []\nassert flatten([[[]]]) == []",
    },
    {
        "name": "is_anagram",
        "prompt": "Write a Python function `is_anagram(a: str, b: str) -> bool` ignoring case and spaces. Return only the function code.",
        "tests": "assert is_anagram('Listen', 'Silent')\nassert is_anagram('Dormitory', 'dirty room')\nassert not is_anagram('abc', 'abd')",
    },
    {
        "name": "two_sum",
        "prompt": "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int]` returning indices i < j with nums[i] + nums[j] == target. Assume exactly one answer. Return only the function code.",
        "tests": "assert two_sum([2,7,11,15], 9) == (0,1)\nassert two_sum([3,2,4], 6) == (1,2)\nassert two_sum([1,5,3], 8) == (1,2)",
    },
    {
        "name": "merge_sorted",
        "prompt": "Write a Python function `merge_sorted(a: list[int], b: list[int]) -> list[int]` merging two sorted lists into one sorted list. Return only the function code.",
        "tests": "assert merge_sorted([1,3],[2,4]) == [1,2,3,4]\nassert merge_sorted([],[]) == []\nassert merge_sorted([1],[2]) == [1,2]",
    },
    {
        "name": "caesar",
        "prompt": "Write a Python function `caesar(s: str, k: int) -> str` applying a Caesar shift to letters only, preserving case and other characters. Return only the function code.",
        "tests": "assert caesar('abc', 1) == 'bcd'\nassert caesar('XYZ', 3) == 'ABC'\nassert caesar('a-b!', 2) == 'c-d!'",
    },
    {
        "name": "valid_parens",
        "prompt": "Write a Python function `valid_parens(s: str) -> bool` checking balanced (), [], {} brackets. Return only the function code.",
        "tests": "assert valid_parens('()[]{}')\nassert valid_parens('([{}])')\nassert not valid_parens('(]')\nassert not valid_parens('(')",
    },
]


def extract_code(text: str) -> str:
    """Pull the code out of a model response.

    Handles Qwen-style  thinking blocks, multiple fences (picks the longest block,
    which is the real solution rather than a short illustrative snippet), and
    truncated/unclosed fences when the model runs out of tokens mid-code.
    """
    text = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL) if "</think>" in text else text
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*)", text, re.DOTALL)
    if m:
        return m.group(1)
    return text


def run_tests(code: str, tests: str, timeout: int = 15) -> tuple[bool, str]:
    script = code + "\n\n" + tests + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stderr or p.stdout)[-600:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(path).unlink(missing_ok=True)


# --------------------------------------------------------------------------- backends
def load_hf(model_path: str, no_think: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, trust_remote_code=True, attn_implementation="sdpa"
    ).to(device)
    model.eval()

    def generate(prompt: str, max_new_tokens: int = 1024) -> str:
        # Qwen3-style non-thinking prefill: empty  block = answer directly.
        think = " thinking\n\n</think>\n\n" if no_think else ""
        text = f"{IM_START}user\n{prompt}{IM_END}\n{IM_START}assistant\n{think}"
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=max_new_tokens, do_sample=False,
                eos_token_id=[tok.convert_tokens_to_ids(IM_END), tok.eos_token_id],
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).split(IM_END)[0]

    return generate


def load_llama(model_path: str):
    from llama_cpp import Llama

    llm = Llama(model_path=model_path, n_ctx=4096, n_threads=8, verbose=False)

    def generate(prompt: str, max_new_tokens: int = 1024) -> str:
        # Same ChatML prompt as the HF backend, so base/fine-tuned are compared fairly.
        text = f"{IM_START}user\n{prompt}{IM_END}\n{IM_START}assistant\n"
        out = llm.create_completion(
            text, max_tokens=max_new_tokens, temperature=0.0, top_p=1.0,
            stop=[IM_END, IM_START],
        )
        return out["choices"][0]["text"].split(IM_END)[0]

    return generate


def load_electron(model_path: str, tokenizer_path: str, device: str = "auto"):
    """Backend for our own Electron checkpoints (no chat template needed)."""
    import torch

    from .generate import load_model
    from .tokenizer import BPETokenizer

    if device == "auto":
        device = ("cuda" if torch.cuda.is_available() else
                  "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else
                  "cpu")
    dev = torch.device(device)
    model, _ = load_model(model_path, dev)
    tok = BPETokenizer.load(tokenizer_path)

    def generate(prompt: str, max_new_tokens: int = 1024) -> str:
        text = f"{IM_START}user\n{prompt}{IM_END}\n{IM_START}assistant\n"
        ids = torch.tensor([tok.encode(text)], dtype=torch.long, device=dev)
        room = model.cfg.max_seq_len - ids.shape[1] - 1  # KV cache needs one slot of headroom
        if room <= 0:
            return ""
        out = model.generate(ids, max_new_tokens=min(max_new_tokens, room),
                             temperature=1e-5, top_k=1, top_p=None, use_cache=True)
        return tok.decode(out[0, ids.shape[1]:].tolist())

    return generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "llama", "electron"], default="hf")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json for --backend electron")
    ap.add_argument("--out", default="eval_code.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--device", default="auto", help="hf/electron backend device (cpu, mps, cuda)")
    args = ap.parse_args()

    if args.backend == "hf":
        generate = load_hf(args.model)
    elif args.backend == "llama":
        generate = load_llama(args.model)
    else:
        assert args.tokenizer, "--tokenizer is required for --backend electron"
        generate = load_electron(args.model, args.tokenizer, args.device)

    tasks = TASKS[: args.limit] if args.limit else TASKS
    results = []
    t0 = time.time()
    for i, task in enumerate(tasks, 1):
        out = generate(task["prompt"], max_new_tokens=args.max_new_tokens)
        code = extract_code(out)
        try:
            compile(code, "<generated>", "exec")
            syntax_ok = True
        except SyntaxError:
            syntax_ok = False
        ok, err = run_tests(code, task["tests"])
        results.append({"name": task["name"], "passed": ok, "syntax_ok": syntax_ok,
                        "error": err if not ok else "", "output": out[:2000]})
        print(f"[{i}/{len(tasks)}] {task['name']:<14} {'PASS' if ok else 'FAIL'}  {err.splitlines()[-1] if (err and not ok) else ''}")

    passed = sum(r["passed"] for r in results)
    syntax = sum(r["syntax_ok"] for r in results)
    summary = {
        "model": args.model, "backend": args.backend,
        "passed": passed, "syntax_valid": syntax, "total": len(results),
        "pass@1": round(passed / len(results), 3),
        "syntax_rate": round(syntax / len(results), 3),
        "minutes": round((time.time() - t0) / 60, 1), "results": results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
