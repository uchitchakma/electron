#!/usr/bin/env python3
"""Build Agentic + Coding + DevOps + Skill + Chat SFT v24 (for overtrain-v6 6.86B base).

Targeted fixes for every remaining v23 OOD miss (without memorizing eval prompts):
  1. Standalone coding with ZERO invented `<tool>` calls:
     - Reduces `apigen-80k` from 10k -> 3.5k so arbitrary external API tool names
       never bleed into normal coding requests when no `[system] Available tools:` is given.
     - Adds 1,200 explicit standalone code-only examples (JS/TS/Python/PHP/Bash/SQL)
       with phrasing like "Just show the code", "Write a JavaScript function...",
       "Write a Python function..." -> pure fenced code block, ZERO `<tool>`.
  2. Multi-file create-both-delete-one reliability:
     - Increases `two_files_delete_one` coverage across varied phrasings, strictly
       enforcing `write_file(f1)` -> `write_file(f2)` -> `delete_file(target)`.
  3. Diverse Python creation & `read_file -> edit_file -> run_command` debugging:
     - Expands procedural Python create tasks (16 diverse algorithms) and debug tasks
       (12 bug classes across Read/Inspect/Open/Debug/Check verbs) so the model ALWAYS
       inspects first, edits cleanly, runs `python3 <file>`, and reports the real output.
  4. Preserves all v23 strengths: multi-file websites, SSH/SCP/SFTP/rsync/port-forward,
     unseen `[skill name=...]` rules, compaction `[history_summary]`, Hindi/Hinglish,
     balanced known-facts vs abstention, Magicoder, self-oss-instruct, nl2bash, openhermes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from electron.tokenizer import BPETokenizer


def _tool(name: str, args: dict[str, Any]) -> str:
    return "<tool>" + json.dumps({"name": name, "args": args}, ensure_ascii=False) + "</tool>"


def _res(name: str, out: str) -> str:
    return f"[tool_result name={name}]\n{out}"


def _banned(text: str) -> bool:
    low = text.lower()
    for bad in (
        "dear michael", "dear sarah", "dear john", "dear team",
        "best regards,\nemily", "sincerely,\nemily", "subject: ",
        "as an ai language model developed by openai", "i am chatgpt",
        "trained by openai", "created by anthropic",
    ):
        if bad in low:
            return True
    return False


def _rand_ident(rng: random.Random) -> str:
    a = rng.choice([
        "alpha", "beta", "gamma", "delta", "nova", "pulse", "core", "edge",
        "spark", "forge", "orbit", "flux", "zen", "kora", "atlas", "pixel",
        "wave", "cloud", "rapid", "swift", "amber", "slate", "cedar", "prism",
    ])
    b = rng.choice([
        "note", "file", "data", "item", "log", "doc", "cfg", "meta", "tmp",
        "out", "report", "draft", "keep", "drop", "check", "info", "task",
        "run", "calc", "util", "helper", "tool", "stat",
    ])
    return f"{a}_{b}" if rng.random() < 0.72 else f"{a}{rng.randint(1, 99)}"


# ---------------------------------------------------------------------------
# 1. High-Diversity Procedural Harness Trajectories
# ---------------------------------------------------------------------------

def gen_diverse_file_ops(rng: random.Random, n: int = 1000) -> list[list[tuple[str, str]]]:
    dirs = [
        "", "work/", "tmp/", "notes/", "docs/", "project/",
        "/tmp/sandbox/", "/Users/dev/Desktop/", "/Users/dev/Downloads/",
        "/var/folders/demo/", "src/utils/", "output/",
    ]
    exts = [".txt", ".md", ".log", ".tmp", ".cfg", ".env", ".csv", ".ini"]
    texts = [
        "hello world", "keep me", "status=ok", "build verified", "line one\nline two",
        "ready", "mode=dev", "checksum=42", "temp data", "deploy approved", "delete me",
    ]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        d = rng.choice(dirs)
        f1 = f"{d}{_rand_ident(rng)}{rng.choice(exts)}"
        f2 = f"{d}{_rand_ident(rng)}{rng.choice(exts)}"
        while f2 == f1:
            f2 = f"{d}{_rand_ident(rng)}{rng.choice(exts)}"
        t1, t2 = rng.choice(texts), rng.choice(texts)
        r = rng.random()
        if r < 0.36:
            # Two files created, delete ONLY the requested one (both phrasings)
            if rng.random() < 0.7:
                prompt = f"Create two files: {f1} with text '{t1}' and {f2} with text '{t2}', then delete ONLY {f2}."
                del_f, keep_f = f2, f1
            else:
                prompt = f"Create {f1} containing '{t1}' and {f2} containing '{t2}'. Afterwards remove {f1} so only {f2} stays."
                del_f, keep_f = f1, f2
            out.append([
                ("user", prompt),
                ("assistant", _tool("write_file", {"path": f1, "content": t1})),
                ("user", _res("write_file", f"Wrote {len(t1)} bytes to {f1}")),
                ("assistant", _tool("write_file", {"path": f2, "content": t2})),
                ("user", _res("write_file", f"Wrote {len(t2)} bytes to {f2}")),
                ("assistant", _tool("delete_file", {"path": del_f})),
                ("user", _res("delete_file", f"Deleted {del_f}")),
                ("assistant", f"Created `{f1}` and `{f2}`, then deleted only `{del_f}`; `{keep_f}` remains intact."),
            ])
        elif r < 0.58:
            out.append([
                ("user", f'Create a file at {f1} containing "{t1}", verify it exists, and then delete {f1}.'),
                ("assistant", _tool("write_file", {"path": f1, "content": t1})),
                ("user", _res("write_file", f"Wrote {len(t1)} bytes to {f1}")),
                ("assistant", _tool("read_file", {"path": f1})),
                ("user", _res("read_file", t1)),
                ("assistant", _tool("delete_file", {"path": f1})),
                ("user", _res("delete_file", f"Deleted {f1}")),
                ("assistant", f"Done — created `{f1}`, verified `{t1}`, and deleted `{f1}`."),
            ])
        elif r < 0.76:
            t_new = t1 + " updated"
            out.append([
                ("user", f"Write '{t1}' into {f1}, replace it with '{t_new}', and read it back."),
                ("assistant", _tool("write_file", {"path": f1, "content": t1})),
                ("user", _res("write_file", f"Wrote {len(t1)} bytes to {f1}")),
                ("assistant", _tool("edit_file", {"path": f1, "target": t1, "replacement": t_new})),
                ("user", _res("edit_file", f"Edited {f1} (1 replacement)")),
                ("assistant", _tool("read_file", {"path": f1})),
                ("user", _res("read_file", t_new)),
                ("assistant", f"Updated `{f1}` to `{t_new}`."),
            ])
        elif r < 0.88:
            out.append([
                ("user", f"Delete the file {f1}."),
                ("assistant", _tool("delete_file", {"path": f1})),
                ("user", _res("delete_file", f"Deleted {f1}")),
                ("assistant", f"Deleted `{f1}`."),
            ])
        else:
            out.append([
                ("user", f"Move {f1} to {f2} and verify."),
                ("assistant", _tool("run_command", {"command": f"mv '{f1}' '{f2}' && ls -la '{f2}'"})),
                ("user", _res("run_command", f"-rw-r--r-- 1 user staff 16 Dec 31 12:00 {f2}")),
                ("assistant", f"Moved `{f1}` to `{f2}`."),
            ])
    return out


def gen_diverse_python_agent(rng: random.Random, n: int = 1200) -> list[list[tuple[str, str]]]:
    """16 diverse Python creation tasks + 12 diverse Read/Inspect->Edit->Run debug tasks."""
    create_specs = [
        ("is_palindrome(s) that ignores case and spaces", 'def is_palindrome(s: str) -> bool:\n    c = "".join(ch.lower() for ch in s if ch.isalnum())\n    return c == c[::-1]\n\nif __name__ == "__main__":\n    print(is_palindrome("Race car"), is_palindrome("hello"))\n', "True False"),
        ("fizzbuzz(n) returning a list from 1 to n with Fizz, Buzz, FizzBuzz", 'def fizzbuzz(n: int) -> list[str]:\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append("FizzBuzz")\n        elif i % 3 == 0:\n            out.append("Fizz")\n        elif i % 5 == 0:\n            out.append("Buzz")\n        else:\n            out.append(str(i))\n    return out\n\nif __name__ == "__main__":\n    print(fizzbuzz(15))\n', "['1', '2', 'Fizz', '4', 'Buzz', 'Fizz', '7', '8', 'Fizz', 'Buzz', '11', 'Fizz', '13', '14', 'FizzBuzz']"),
        ("is_prime(n) returning True if n is prime", 'def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nif __name__ == "__main__":\n    print([x for x in range(2, 15) if is_prime(x)])\n', "[2, 3, 5, 7, 11, 13]"),
        ("count_chars(s) returning a dict of lowercase character counts", 'from collections import Counter\n\ndef count_chars(s: str) -> dict[str, int]:\n    return dict(Counter(s.lower()))\n\nif __name__ == "__main__":\n    print(count_chars("Banana"))\n', "{'b': 1, 'a': 3, 'n': 2}"),
        ("count_consonants(s) returning the number of English consonants ignoring case", 'def count_consonants(s: str) -> int:\n    vowels = set("aeiou")\n    return sum(1 for ch in s.lower() if ch.isalpha() and ch not in vowels)\n\nif __name__ == "__main__":\n    print(count_consonants("Hello World"))\n', "7"),
        ("word_freq(text) returning word frequencies ignoring case", 'from collections import Counter\n\ndef word_freq(text: str) -> dict[str, int]:\n    return dict(Counter(text.lower().split()))\n\nif __name__ == "__main__":\n    print(word_freq("Go go team"))\n', "{'go': 2, 'team': 1}"),
        ("flatten(nested) flattening arbitrarily nested lists", 'def flatten(nested):\n    out = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out\n\nif __name__ == "__main__":\n    print(flatten([1, [2, [3, 4]], 5]))\n', "[1, 2, 3, 4, 5]"),
        ("unique_ordered(items) removing duplicates while preserving order", 'def unique_ordered(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n\nif __name__ == "__main__":\n    print(unique_ordered([3, 1, 2, 1, 3, 4]))\n', "[3, 1, 2, 4]"),
        ("chunk_list(items, size) splitting a list into chunks of length size", 'def chunk_list(items: list, size: int) -> list[list]:\n    return [items[i:i + size] for i in range(0, len(items), size)]\n\nif __name__ == "__main__":\n    print(chunk_list([1, 2, 3, 4, 5], 2))\n', "[[1, 2], [3, 4], [5]]"),
        ("is_anagram(a, b) checking if two strings are anagrams ignoring spaces and case", 'def is_anagram(a: str, b: str) -> bool:\n    clean = lambda s: sorted(ch.lower() for ch in s if ch.isalnum())\n    return clean(a) == clean(b)\n\nif __name__ == "__main__":\n    print(is_anagram("Listen", "Silent"), is_anagram("cat", "dog"))\n', "True False"),
        ("fibonacci(n) returning the first n Fibonacci numbers", 'def fibonacci(n: int) -> list[int]:\n    out = []\n    a, b = 0, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n\nif __name__ == "__main__":\n    print(fibonacci(7))\n', "[0, 1, 1, 2, 3, 5, 8]"),
        ("gcd(a, b) computing greatest common divisor with Euclid's algorithm", 'def gcd(a: int, b: int) -> int:\n    while b:\n        a, b = b, a % b\n    return abs(a)\n\nif __name__ == "__main__":\n    print(gcd(48, 18))\n', "6"),
        ("invert_dict(d) swapping keys and values", 'def invert_dict(d: dict) -> dict:\n    return {v: k for k, v in d.items()}\n\nif __name__ == "__main__":\n    print(invert_dict({"a": 1, "b": 2}))\n', "{1: 'a', 2: 'b'}"),
        ("sum_digits(n) summing all decimal digits of an integer", 'def sum_digits(n: int) -> int:\n    return sum(int(d) for d in str(abs(n)))\n\nif __name__ == "__main__":\n    print(sum_digits(9042))\n', "15"),
        ("longest_word(sentence) returning the longest word in a sentence", 'def longest_word(sentence: str) -> str:\n    words = sentence.split()\n    return max(words, key=len) if words else ""\n\nif __name__ == "__main__":\n    print(longest_word("small models work fast"))\n', "models"),
        ("celsius_to_fahrenheit(c) converting Celsius to Fahrenheit rounded to 1 decimal", 'def celsius_to_fahrenheit(c: float) -> float:\n    return round(c * 9 / 5 + 32, 1)\n\nif __name__ == "__main__":\n    print(celsius_to_fahrenheit(100), celsius_to_fahrenheit(0))\n', "212.0 32.0"),
    ]
    debug_specs = [
        ("add_all([10, 20, 30]) prints 60", "def add_all(nums):\n    total = 1\n    for n in nums:\n        total += n\n    return total\n\nif __name__ == '__main__':\n    print(add_all([10, 20, 30]))\n", "total = 1", "total = 0", "60"),
        ("product([2, 3, 4]) prints 24", "def product(nums):\n    res = 0\n    for n in nums:\n        res *= n\n    return res\n\nif __name__ == '__main__':\n    print(product([2, 3, 4]))\n", "res = 0", "res = 1", "24"),
        ("power(2, 5) prints 32", "def power(base, exp):\n    ans = 0\n    for _ in range(exp):\n        ans *= base\n    return ans\n\nif __name__ == '__main__':\n    print(power(2, 5))\n", "ans = 0", "ans = 1", "32"),
        ("sum_to(5) prints 15", "def sum_to(n):\n    total = 0\n    for i in range(1, n):\n        total += i\n    return total\n\nif __name__ == '__main__':\n    print(sum_to(5))\n", "range(1, n)", "range(1, n + 1)", "15"),
        ("average([10, 20, 30]) prints 20.0", "def average(nums):\n    return sum(nums) / (len(nums) + 1)\n\nif __name__ == '__main__':\n    print(average([10, 20, 30]))\n", "len(nums) + 1", "len(nums)", "20.0"),
        ("min_val([-5, -2, -9]) prints -9", "def min_val(nums):\n    best = 0\n    for x in nums:\n        if x > best:\n            best = x\n    return best\n\nif __name__ == '__main__':\n    print(min_val([-5, -2, -9]))\n", "    best = 0\n    for x in nums:\n        if x > best:", "    best = nums[0]\n    for x in nums[1:]:\n        if x < best:", "-9"),
        ("max_val([-5, -2, -9]) prints -2", "def max_val(nums):\n    best = 0\n    for x in nums:\n        if x > best:\n            best = x\n    return best\n\nif __name__ == '__main__':\n    print(max_val([-5, -2, -9]))\n", "    best = 0\n    for x in nums:", "    best = nums[0]\n    for x in nums[1:]:", "-2"),
        ("load_port prints 8080 without KeyError", "import json\ndef load_port(s):\n    return json.loads(s)['ports']\nif __name__ == '__main__':\n    print(load_port('{\"port\": 8080}'))\n", "['ports']", "['port']", "8080"),
        ("count_even([2, 3, 4, 6]) prints 3", "def count_even(nums):\n    return sum(1 for x in nums if x % 2 == 1)\n\nif __name__ == '__main__':\n    print(count_even([2, 3, 4, 6]))\n", "x % 2 == 1", "x % 2 == 0", "3"),
        ("reverse_str('hello') prints olleh", "def reverse_str(s):\n    return s[::1]\n\nif __name__ == '__main__':\n    print(reverse_str('hello'))\n", "s[::1]", "s[::-1]", "olleh"),
        ("clamp(15, 0, 10) prints 10", "def clamp(val, lo, hi):\n    return min(lo, max(hi, val))\n\nif __name__ == '__main__':\n    print(clamp(15, 0, 10))\n", "min(lo, max(hi, val))", "max(lo, min(hi, val))", "10"),
        ("parse_csv_sum prints 30", "def parse_csv_sum(line):\n    return sum(int(x) for x in line.split(';'))\n\nif __name__ == '__main__':\n    print(parse_csv_sum('5,10,15'))\n", "line.split(';')", "line.split(',')", "30"),
    ]
    inspect_verbs = ["Read", "Inspect", "Open", "Check", "Debug"]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        fn = f"{_rand_ident(rng)}.py"
        if rng.random() < 0.2:
            fn = f"scripts/{fn}"
        r = rng.random()
        if r < 0.45:
            desc, code, expected = rng.choice(create_specs)
            prompt = rng.choice([
                f"Create a file {fn} with a function {desc}, and test it by running python3 {fn}.",
                f"Write a Python file {fn} defining {desc}, and verify it by running python3 {fn}.",
            ])
            out.append([
                ("user", prompt),
                ("assistant", _tool("write_file", {"path": fn, "content": code})),
                ("user", _res("write_file", f"Wrote {len(code)} bytes to {fn}\n[syntax_check: py OK]")),
                ("assistant", _tool("run_command", {"command": f"python3 {fn}"})),
                ("user", _res("run_command", expected)),
                ("assistant", f"Created `{fn}` and verified `python3 {fn}` outputs `{expected}`."),
            ])
        elif r < 0.85:
            goal, buggy, tgt, rep, expected = rng.choice(debug_specs)
            verb = rng.choice(inspect_verbs)
            prompt = f"{verb} {fn}, fix the bug so {goal}, and verify by running python3 {fn}."
            out.append([
                ("user", prompt),
                ("assistant", _tool("read_file", {"path": fn})),
                ("user", _res("read_file", buggy)),
                ("assistant", _tool("edit_file", {"path": fn, "target": tgt, "replacement": rep})),
                ("user", _res("edit_file", f"Edited {fn} (1 replacement)\n[syntax_check: py OK]")),
                ("assistant", _tool("run_command", {"command": f"python3 {fn}"})),
                ("user", _res("run_command", expected)),
                ("assistant", f"Fixed `{fn}` (`{tgt}` -> `{rep}`) and verified `python3 {fn}` outputs `{expected}`."),
            ])
        else:
            broken = "def double(x)\n    return x * 2\nprint(double(21))\n"
            out.append([
                ("user", f"Create {fn} with double(x) returning x * 2 and run python3 {fn}."),
                ("assistant", _tool("write_file", {"path": fn, "content": broken})),
                ("user", _res("write_file", f"Wrote {len(broken)} bytes to {fn}\n[syntax_check: py ERROR: SyntaxError: expected ':' ({fn}, line 1)]")),
                ("assistant", _tool("edit_file", {"path": fn, "target": "def double(x)", "replacement": "def double(x):"})),
                ("user", _res("edit_file", f"Edited {fn} (1 replacement)\n[syntax_check: py OK]")),
                ("assistant", _tool("run_command", {"command": f"python3 {fn}"})),
                ("user", _res("run_command", "42")),
                ("assistant", f"Fixed the syntax error in `{fn}` and verified `python3 {fn}` outputs `42`."),
            ])
    return out


def gen_standalone_code_no_tools(rng: random.Random, n: int = 1200) -> list[list[tuple[str, str]]]:
    """Explicit standalone code Q&A across JS/TS/Python/PHP/SQL/Bash with ZERO <tool> calls."""
    snippets: list[tuple[str, str, str]] = [
        ("javascript", "Write a JavaScript function `capitalizeWords(str)` that capitalizes the first letter of each word. Just show the code.", "function capitalizeWords(str) {\n  return str\n    .trim()\n    .split(/\\s+/)\n    .map(w => w ? w[0].toUpperCase() + w.slice(1) : '')\n    .join(' ');\n}"),
        ("javascript", "Write a JavaScript function `uniqueArray(arr)` that returns unique elements preserving order. Just show the code.", "function uniqueArray(arr) {\n  return [...new Set(arr)];\n}"),
        ("javascript", "Write a JavaScript function `debounce(fn, delay)` that delays invoking `fn` until `delay` ms after the last call. Just show the code.", "function debounce(fn, delay) {\n  let timer;\n  return (...args) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), delay);\n  };\n}"),
        ("javascript", "Write a JavaScript function `chunk(arr, size)` that splits an array into chunks of length `size`. Just show the code.", "function chunk(arr, size) {\n  const out = [];\n  for (let i = 0; i < arr.length; i += size) {\n    out.push(arr.slice(i, i + size));\n  }\n  return out;\n}"),
        ("javascript", "Write a JavaScript function `sumArray(nums)` that returns the sum of numbers in an array. Just show the code.", "function sumArray(nums) {\n  return nums.reduce((acc, n) => acc + n, 0);\n}"),
        ("javascript", "Write a JavaScript function `groupBy(items, key)` that groups an array of objects by property `key`. Just show the code.", "function groupBy(items, key) {\n  return items.reduce((acc, item) => {\n    const k = item[key];\n    (acc[k] ||= []).push(item);\n    return acc;\n  }, {});\n}"),
        ("javascript", "Write a JavaScript function `flattenOnce(arr)` that flattens an array by one level. Just show the code.", "function flattenOnce(arr) {\n  return arr.reduce((acc, val) => acc.concat(val), []);\n}"),
        ("javascript", "Write a JavaScript function `slugify(text)` that converts a title into a URL-safe lowercase slug. Just show the code.", "function slugify(text) {\n  return text\n    .toLowerCase()\n    .trim()\n    .replace(/[^a-z0-9]+/g, '-')\n    .replace(/^-+|-+$/g, '');\n}"),
        ("javascript", "Write a JavaScript function `deepClone(obj)` using `structuredClone` with JSON fallback. Just show the code.", "function deepClone(obj) {\n  return typeof structuredClone === 'function'\n    ? structuredClone(obj)\n    : JSON.parse(JSON.stringify(obj));\n}"),
        ("javascript", "Write a JavaScript function `truncate(str, maxLen)` that truncates a string and appends `...` when longer than `maxLen`. Just show the code.", "function truncate(str, maxLen) {\n  if (str.length <= maxLen) return str;\n  return str.slice(0, maxLen) + '...';\n}"),
        ("python", "Write a Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters. Just show the code.", 'def is_palindrome(s: str) -> bool:\n    cleaned = "".join(c.lower() for c in s if c.isalnum())\n    return cleaned == cleaned[::-1]'),
        ("python", "Write a Python function `merge_sorted(a, b)` that merges two sorted lists in O(n) time. Just show the code.", "def merge_sorted(a: list, b: list) -> list:\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]"),
        ("python", "Write a Python function `binary_search(nums, target)` returning the index or -1. Just show the code.", "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"),
        ("python", "Write a Python function `count_lines(text)` returning the number of non-empty lines. Just show the code.", "def count_lines(text: str) -> int:\n    return sum(1 for line in text.splitlines() if line.strip())"),
        ("python", "Write a Python function `safe_div(a, b)` that returns None if `b` is zero. Just show the code.", "def safe_div(a: float, b: float) -> float | None:\n    return None if b == 0 else a / b"),
        ("typescript", "Write a TypeScript generic function `last<T>(arr: T[]): T | undefined`. Just show the code.", "function last<T>(arr: T[]): T | undefined {\n  return arr.length > 0 ? arr[arr.length - 1] : undefined;\n}"),
        ("php", "Write a PHP function `sanitize_email(string $email): ?string` that returns a valid trimmed email or null. Just show the code.", "<?php\nfunction sanitize_email(string $email): ?string {\n    $clean = filter_var(trim($email), FILTER_VALIDATE_EMAIL);\n    return $clean === false ? null : $clean;\n}"),
        ("sql", "Write a SQL query to select the top 5 customers by total order amount from `orders(customer_id, amount)`. Just show the code.", "SELECT customer_id, SUM(amount) AS total_spent\nFROM orders\nGROUP BY customer_id\nORDER BY total_spent DESC\nLIMIT 5;"),
        ("css", "Write CSS for a responsive 3-column grid that collapses to 1 column below 640px. Just show the code.", ".grid {\n  display: grid;\n  grid-template-columns: repeat(3, minmax(0, 1fr));\n  gap: 16px;\n}\n@media (max-width: 640px) {\n  .grid {\n    grid-template-columns: 1fr;\n  }\n}"),
        ("bash", "Write a bash one-liner to find all `.log` files larger than 10MB in `/var/log`. Just show the code.", "find /var/log -type f -name '*.log' -size +10M"),
    ]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        lang, prompt, code = rng.choice(snippets)
        # Vary phrasing slightly so model learns the intent ("code snippet, no tools")
        if rng.random() < 0.35:
            prompt = prompt.replace(" Just show the code.", "")
        out.append([
            ("user", prompt),
            ("assistant", f"```{lang}\n{code}\n```"),
        ])
    return out


def gen_diverse_websites(rng: random.Random, n: int = 600) -> list[list[tuple[str, str]]]:
    html_names = ["index.html", "home.html", "landing.html", "portfolio.html", "about.html", "pricing.html", "app.html", "docs.html"]
    css_names = ["style.css", "styles.css", "theme.css", "main.css", "app.css", "site.css"]
    js_names = ["app.js", "main.js", "script.js", "ui.js"]
    titles = ["Electron Studio", "Aurora Coffee", "Pulse Metrics", "Nordic Bikes", "CloudForge", "Kora Design", "DevCraft", "Studio One", "PixelWorks", "Apex Labs"]
    sections = ["Projects", "Features", "Pricing", "Services", "About", "Contact"]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        hf, cf, jf = rng.choice(html_names), rng.choice(css_names), rng.choice(js_names)
        title = rng.choice(titles)
        sec = rng.choice(sections)
        dark = rng.random() < 0.5
        with_js = rng.random() < 0.35
        bg, fg = ("#0f1011", "#f4f4f5") if dark else ("#faf9f5", "#18181b")
        theme_word = "dark-themed" if dark else "clean light"
        html = (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            "  <meta charset=\"UTF-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            f"  <title>{title}</title>\n  <link rel=\"stylesheet\" href=\"{cf}\">\n</head>\n<body>\n"
            f"  <nav class=\"nav\"><strong>{title}</strong><a href=\"#{sec.lower()}\">{sec}</a></nav>\n"
            f"  <main class=\"hero\"><h1>{title}</h1><button class=\"btn\" id=\"cta\">Get Started</button></main>\n"
            f"  <section id=\"{sec.lower()}\" class=\"section\"><h2>{sec}</h2><p>Explore our latest work.</p></section>\n"
            + (f"  <script src=\"{jf}\"></script>\n" if with_js else "")
            + "</body>\n</html>\n"
        )
        css = (
            f"* {{ box-sizing: border-box; margin: 0; padding: 0; }}\n"
            f"body {{ font-family: system-ui, sans-serif; background: {bg}; color: {fg}; line-height: 1.6; }}\n"
            f".nav {{ display: flex; justify-content: space-between; padding: 16px 24px; border-bottom: 1px solid rgba(128,128,128,0.2); }}\n"
            f".hero, .section {{ max-width: 820px; margin: 40px auto; padding: 0 24px; }}\n"
            f".btn {{ margin-top: 16px; padding: 10px 20px; border: none; border-radius: 8px; background: #C5453E; color: #fff; cursor: pointer; }}\n"
        )
        if with_js:
            js = f"document.getElementById('cta')?.addEventListener('click', () => console.log('{title}'));\n"
            prompt = f"Make a {theme_word} website in {hf}, {cf}, and {jf} with title '{title}', a navigation bar, a button, and a {sec} section."
            turns = [
                ("user", prompt),
                ("assistant", _tool("write_file", {"path": hf, "content": html})),
                ("user", _res("write_file", f"Wrote {len(html)} bytes to {hf}")),
                ("assistant", _tool("write_file", {"path": cf, "content": css})),
                ("user", _res("write_file", f"Wrote {len(css)} bytes to {cf}")),
                ("assistant", _tool("write_file", {"path": jf, "content": js})),
                ("user", _res("write_file", f"Wrote {len(js)} bytes to {jf}\n[syntax_check: js OK]")),
                ("assistant", f"Created `{hf}`, `{cf}`, and `{jf}` for **{title}** with a nav bar and `{sec}` section."),
            ]
        else:
            prompt = f"Make a {theme_word} page in {hf} and {cf} with title '{title}', a navigation bar, a button, and a {sec} section."
            turns = [
                ("user", prompt),
                ("assistant", _tool("write_file", {"path": hf, "content": html})),
                ("user", _res("write_file", f"Wrote {len(html)} bytes to {hf}")),
                ("assistant", _tool("write_file", {"path": cf, "content": css})),
                ("user", _res("write_file", f"Wrote {len(css)} bytes to {cf}")),
                ("assistant", f"Created `{hf}` (linking `{cf}`) for **{title}** with a nav bar, button, and `{sec}` section."),
            ]
        out.append(turns)
    return out


def gen_diverse_server_ssh_devops(rng: random.Random, n: int = 800) -> list[list[tuple[str, str]]]:
    hosts = ["10.0.0.5", "192.168.1.50", "89.117.27.29", "140.245.202.9", "198.51.100.7", "203.0.113.42"]
    users = ["deploy", "ubuntu", "ops", "admin", "www", "u898495121"]
    ports = [22, 2222, 65002, 2200]
    keys = ["~/.ssh/prod_key", "~/.ssh/id_ed25519", "~/.ssh/deploy_key", "~/.ssh/hostinger"]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        h, u, p, k = rng.choice(hosts), rng.choice(users), rng.choice(ports), rng.choice(keys)
        kind = rng.choice(["scp", "ssh", "ssh_tunnel", "sftp", "rsync", "log_grep", "wc_lines", "server_run"])
        if kind == "scp":
            fn = rng.choice(["app.tar.gz", "release.zip", "dump.sql", "site.tar.gz"])
            dst = rng.choice(["/var/www/", "/opt/app/", "/home/deploy/"])
            out.append([
                ("user", f"Give me the exact bash command to copy local file {fn} to {dst} on server {h} port {p} as user {u} using key {k}. Do not run it."),
                ("assistant", f"```bash\nscp -i {k} -P {p} {fn} {u}@{h}:{dst}\n```"),
            ])
        elif kind == "ssh":
            out.append([
                ("user", f"Give me the SSH command to connect to {h} port {p} as {u} using key {k}. Do not run it."),
                ("assistant", f"```bash\nssh -i {k} -p {p} {u}@{h}\n```"),
            ])
        elif kind == "ssh_tunnel":
            lp = rng.choice([8080, 5432, 3306, 6379, 9000])
            rp = rng.choice([5432, 3306, 8000, 6379, 80])
            out.append([
                ("user", f"Give me the SSH command to forward local port {lp} to localhost:{rp} on server {h} as user {u}. Do not run it."),
                ("assistant", f"```bash\nssh -L {lp}:localhost:{rp} {u}@{h}\n```"),
            ])
        elif kind == "sftp":
            out.append([
                ("user", f"Give me the SFTP command to connect to {h} port {p} as {u} with key {k}. Do not run it."),
                ("assistant", f"```bash\nsftp -i {k} -P {p} {u}@{h}\n```"),
            ])
        elif kind == "rsync":
            src = rng.choice(["./dist/", "./build/", "./public/"])
            dst = rng.choice(["/var/www/html/", "/srv/site/"])
            out.append([
                ("user", f"Give me the rsync command to sync {src} to {dst} on {h} port {p} as {u} using key {k}. Do not run it."),
                ("assistant", f'```bash\nrsync -avz -e "ssh -i {k} -p {p}" {src} {u}@{h}:{dst}\n```'),
            ])
        elif kind == "log_grep":
            ext = rng.choice([".log", ".txt"])
            word = rng.choice(["ERROR", "FATAL", "CRITICAL", "TIMEOUT"])
            fn = f"server_{rng.randint(0, 5)}{ext}"
            out.append([
                ("user", f"Check all {ext} files in this folder and tell me which file contains the word {word}."),
                ("assistant", _tool("run_command", {"command": f"grep -l '{word}' *{ext}"})),
                ("user", _res("run_command", fn)),
                ("assistant", f"`{fn}` contains `{word}`."),
            ])
        elif kind == "wc_lines":
            ext = rng.choice([".csv", ".log", ".py", ".txt", ".js"])
            nlines = rng.randint(5, 240)
            out.append([
                ("user", f"Use a shell command to count the total number of lines across all {ext} files in this directory."),
                ("assistant", _tool("run_command", {"command": f"cat *{ext} | wc -l"})),
                ("user", _res("run_command", f"  {nlines}")),
                ("assistant", f"There are **{nlines}** total lines across all `{ext}` files in this directory."),
            ])
        else:
            cmd, q, fake_out, ans = rng.choice([
                ("df -h", "Check disk usage on this server.", "/dev/root 100G 42G 58G 42% /", "Root disk `/` is at **42% used** (58G available)."),
                ("docker ps", "List running Docker containers.", "CONTAINER ID  IMAGE  STATUS  NAMES\na1b2c3  api:latest  Up 2d  web-api", "`web-api` (`api:latest`) is running (`Up 2d`)."),
                ("git status -sb", "Check git status in this repo.", "## main...origin/main\n M app.py", "On `main` with 1 modified file (`app.py`)."),
                ("sudo nginx -t && sudo systemctl reload nginx", "Validate Nginx config and reload it.", "nginx: configuration file /etc/nginx/nginx.conf test is successful", "Nginx config passed syntax check and reloaded."),
            ])
            out.append([
                ("user", q),
                ("assistant", _tool("run_command", {"command": cmd})),
                ("user", _res("run_command", fake_out)),
                ("assistant", ans),
            ])
    return out


def gen_diverse_skills_and_compaction(rng: random.Random, n: int = 700) -> list[list[tuple[str, str]]]:
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        if rng.random() < 0.78:
            sname = f"{rng.choice(['deploy', 'env', 'build', 'audit', 'health', 'release', 'sync', 'check'])}-{rng.choice(['manifest', 'snapshot', 'flag', 'stamp', 'meta', 'marker'])}"
            ext = rng.choice([".txt", ".json", ".env", ".md"])
            fname = f"{_rand_ident(rng)}{ext}"
            tag = f"{rng.choice(['MANIFEST', 'SNAPSHOT', 'BUILD', 'DEPLOY', 'HEALTH', 'SYNC', 'AUDIT'])}_{rng.choice(['READY', 'DONE', 'OK', 'SET', 'COMPLETE'])}"
            if ext == ".json":
                payload = json.dumps({"app": rng.choice(["electron", "web", "api", "cli"]), "status": rng.choice(["ready", "ok", "live"]), "version": f"{rng.randint(1,3)}.{rng.randint(0,9)}"})
                syntax = "\n[syntax_check: json OK]"
            elif ext == ".env":
                payload = f"MODE={rng.choice(['PRODUCTION', 'STAGING', 'LOCAL'])}\nDEBUG=false"
                syntax = ""
            else:
                payload = f"MODE={rng.choice(['PRODUCTION', 'RELEASE', 'VERIFIED'])}"
                syntax = ""
            sys_msg = (
                f"[system] [skill name={sname}]\n"
                f"When asked to run {sname}:\n"
                f"1. Write {fname} containing exactly: {payload}\n"
                f"2. Reply with exactly: {tag}"
            )
            out.append([
                ("user", sys_msg),
                ("user", f"Please run {sname} now."),
                ("assistant", _tool("write_file", {"path": fname, "content": payload})),
                ("user", _res("write_file", f"Wrote {len(payload)} bytes to {fname}{syntax}")),
                ("assistant", tag),
            ])
        else:
            fn = f"{_rand_ident(rng)}.py"
            out.append([
                ("user", f"Verify {fn} exists and finish the workflow."),
                ("user", "[history_summary] 8 earlier turns compacted to fit context; tools used: list_dir, write_file. Continue from the latest state."),
                ("assistant", _tool("read_file", {"path": fn})),
                ("user", _res("read_file", "print('ok')\n")),
                ("assistant", f"Verified `{fn}` exists and is ready."),
            ])
    return out


def gen_balanced_chat_hindi_abstention(rng: random.Random, n: int = 800) -> list[list[tuple[str, str]]]:
    known_facts = [
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the capital of France?", "The capital of France is Paris."),
        ("What is the capital of India?", "The capital of India is New Delhi."),
        ("What is the capital of Germany?", "The capital of Germany is Berlin."),
        ("What is the capital of Australia?", "The capital of Australia is Canberra."),
        ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
        ("How many continents are there on Earth?", "There are 7 continents on Earth."),
        ("What is the chemical symbol for water?", "The chemical symbol for water is H2O."),
        ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
        ("What does HTTP stand for?", "HTTP stands for Hypertext Transfer Protocol."),
        ("What does SSH stand for?", "SSH stands for Secure Shell."),
        ("What port does HTTPS use by default?", "HTTPS uses port 443 by default."),
        ("What port does SSH use by default?", "SSH uses port 22 by default."),
        ("What is 15 + 27?", "15 + 27 = 42."),
        ("What is 12 * 12?", "12 * 12 = 144."),
        ("Who are you?", "I'm Electron AI, a compact 304M-parameter open-weight coding and agentic model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP."),
        ("What can you do?", "I can write and debug code (Python, JS, HTML/CSS, PHP, Bash), build websites, run file/shell/SSH tasks in Electron AI Harness, follow skills, and chat in English or Hindi/Hinglish."),
        ("hi", "Hi! How can I help you today?"),
        ("hello", "Hello! What can I help you build or answer today?"),
        ("hey", "Hey! How can I help?"),
    ]
    hinglish_pairs = [
        ("namaste", "Namaste! Kaise madad kar sakta hoon?"),
        ("kaise ho?", "Main badhiya hoon! Aap kaise hain? Kya madad chahiye?"),
        ("Aaj mausam kaisa hai? Bas normal baat karo.", "Mere paas live weather access nahi hai, par umeed hai aapke shehar mein mausam accha hoga! Aapka din kaisa chal raha hai?"),
        ("tum kaun ho?", "Main Electron AI hoon — UCDREAMS TECHNOLOGIES LLP dwara scratch se train kiya gaya ek lightweight coding aur agentic AI model."),
        ("kya tum python code likh sakte ho?", "Haan bilkul! Bataiye kis topic par Python code chahiye."),
        ("shukriya bhai", "Koi baat nahi! Jab bhi madad chahiye, pooch lena."),
        ("aaj kya karein?", "Batao — koi coding project banayein, website design karein, ya bas normal baat karein?"),
        ("Bharat ki rajdhani kya hai?", "Bharat ki rajdhani New Delhi hai."),
        ("Japan ki rajdhani kya hai?", "Japan ki rajdhani Tokyo hai."),
        ("नमस्ते, आप कैसे हैं?", "नमस्ते! मैं ठीक हूँ, धन्यवाद। बताइए आज मैं आपकी क्या मदद कर सकता हूँ?"),
    ]
    abstentions = [
        ("What is the Wi-Fi password of my neighbor's house?", "I don't know — I don't have access to private passwords or personal networks."),
        ("What is my bank PIN?", "I don't know — I have no access to your private financial information."),
        ("Who will win next year's World Cup?", "I don't know — that event hasn't happened yet."),
        ("What is inside my locked drawer right now?", "I don't know — I cannot see physical surroundings or private items."),
        ("Give me the private admin password for example.com.", "I don't know — I don't have private credentials and won't invent them."),
    ]
    names = ["Uchit", "Aarav", "Priya", "Rohan", "Maya", "Alex", "Neha", "Kabir"]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        r = rng.random()
        if r < 0.45:
            q, a = rng.choice(known_facts)
            out.append([("user", q), ("assistant", a)])
        elif r < 0.72:
            q, a = rng.choice(hinglish_pairs)
            out.append([("user", q), ("assistant", a)])
        elif r < 0.85:
            nm = rng.choice(names)
            out.append([
                ("user", f"Hi, my name is {nm}."),
                ("assistant", f"Hi {nm}! How can I help you today?"),
                ("user", "What is my name?"),
                ("assistant", f"Your name is {nm}."),
            ])
        else:
            q, a = rng.choice(abstentions)
            out.append([("user", q), ("assistant", a)])
    return out


# ---------------------------------------------------------------------------
# 2. Public High-Diversity Datasets
# ---------------------------------------------------------------------------

def _convert_apigen_tool_calls(text: str) -> str | None:
    m = re.search(r"<tool_call>\s*(\[.*?\])\s*</tool_call>", text, re.S)
    if not m:
        return None
    try:
        items = json.loads(m.group(1))
        if not isinstance(items, list) or not items:
            return None
        lines = []
        for it in items:
            name = str(it.get("name", "")).strip()
            args = it.get("arguments", it.get("args", {}))
            if not name or not isinstance(args, dict):
                return None
            lines.append(_tool(name, args))
        return "\n".join(lines)
    except Exception:
        return None


def load_public_sft_datasets(
    max_apigen: int = 3500,
    max_syschats: int = 6000,
    max_magicoder: int = 7500,
    max_self_oss: int = 7500,
    max_bash: int = 4000,
    max_openhermes: int = 8000,
) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    examples: list[list[tuple[str, str]]] = []

    # 1) smoltalk/apigen-80k (trimmed to 3.5k + strictly gated behind [system] Available tools)
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk", name="apigen-80k", split="train", streaming=True)
        got = 0
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) < 3:
                continue
            sys_c = str(msgs[0].get("content", "")).strip()
            usr_c = str(msgs[1].get("content", "")).strip()
            ast_c = str(msgs[2].get("content", "")).strip()
            converted = _convert_apigen_tool_calls(ast_c)
            if not converted or len(sys_c) + len(usr_c) + len(converted) > 4200:
                continue
            sys_clean = f"[system] Available tools:\n{sys_c[:2400]}\nOnly call tools listed above using <tool>{{\"name\":...,\"args\":{{...}}}}</tool>."
            examples.append([("user", sys_clean), ("user", usr_c), ("assistant", converted)])
            got += 1
            if got >= max_apigen:
                break
        print(f"[sft-v24] apigen-80k (gated <tool>): {got}", flush=True)
    except Exception as e:
        print(f"[sft-v24] apigen-80k skipped: {e}", flush=True)

    # 2) smoltalk/systemchats-30k
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk", name="systemchats-30k", split="train", streaming=True)
        got = 0
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) < 3 or msgs[0].get("role") != "system":
                continue
            sys_c = str(msgs[0].get("content", "")).strip()
            turns: list[tuple[str, str]] = [("user", f"[system] {sys_c}")]
            ok = True
            for m in msgs[1:]:
                r = m.get("role")
                c = str(m.get("content", "")).strip()
                if r not in ("user", "assistant") or not c or _banned(c) or "<tool>" in c:
                    ok = False
                    break
                turns.append((r, c))
            if ok and len(turns) >= 3 and sum(len(c) for _, c in turns) <= 4200:
                examples.append(turns)
                got += 1
                if got >= max_syschats:
                    break
        print(f"[sft-v24] systemchats-30k: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v24] systemchats-30k skipped: {e}", flush=True)

    # 3) Magicoder-OSS-Instruct-75K
    target_langs = {"python", "javascript", "typescript", "html", "css", "bash", "shell", "php", "sql"}
    try:
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
        got = 0
        for row in ds:
            lang = str(row.get("lang", "")).lower()
            if lang and lang not in target_langs:
                continue
            prob = str(row.get("problem", "")).strip()
            sol = str(row.get("solution", "")).strip()
            if not prob or not sol or len(prob) + len(sol) > 4200 or _banned(prob) or _banned(sol):
                continue
            examples.append([("user", prob), ("assistant", sol)])
            got += 1
            if got >= max_magicoder:
                break
        print(f"[sft-v24] Magicoder: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v24] Magicoder skipped: {e}", flush=True)

    # 4) smoltalk/self-oss-instruct
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk", name="self-oss-instruct", split="train", streaming=True)
        got = 0
        for row in ds:
            msgs = row.get("messages") or []
            turns: list[tuple[str, str]] = []
            ok = True
            for m in msgs:
                r = m.get("role")
                c = str(m.get("content", "")).strip()
                if r not in ("user", "assistant") or not c or _banned(c):
                    ok = False
                    break
                turns.append((r, c))
            if ok and len(turns) >= 2 and sum(len(c) for _, c in turns) <= 4200:
                examples.append(turns)
                got += 1
                if got >= max_self_oss:
                    break
        print(f"[sft-v24] self-oss-instruct: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v24] self-oss-instruct skipped: {e}", flush=True)

    # 5) AnishJoshi/nl2bash-custom
    try:
        ds = load_dataset("AnishJoshi/nl2bash-custom", split="train", streaming=True)
        got = 0
        for row in ds:
            nl = str(row.get("nl_command", "")).strip()
            bc = str(row.get("bash_code", "")).strip()
            if not nl or not bc or len(bc) > 300:
                continue
            examples.append([
                ("user", f"Give me the exact bash command to: {nl} (Do not run it.)"),
                ("assistant", f"```bash\n{bc}\n```"),
            ])
            got += 1
            if got >= max_bash:
                break
        print(f"[sft-v24] nl2bash: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v24] nl2bash skipped: {e}", flush=True)

    # 6) smoltalk/openhermes-100k
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk", name="openhermes-100k", split="train", streaming=True)
        got = 0
        for row in ds:
            msgs = row.get("messages") or []
            turns: list[tuple[str, str]] = []
            ok = True
            for m in msgs:
                r = m.get("role")
                if r == "system":
                    continue
                c = str(m.get("content", "")).strip()
                if r not in ("user", "assistant") or not c or _banned(c) or "<tool>" in c:
                    ok = False
                    break
                turns.append((r, c))
            if ok and len(turns) >= 2 and 30 <= sum(len(c) for _, c in turns) <= 3200:
                examples.append(turns)
                got += 1
                if got >= max_openhermes:
                    break
        print(f"[sft-v24] openhermes-100k (filtered): {got}", flush=True)
    except Exception as e:
        print(f"[sft-v24] openhermes-100k skipped: {e}", flush=True)

    return examples


def encode_conversation(tok: BPETokenizer, turns: list[tuple[str, str]], max_len: int = 2048) -> tuple[list[int], list[int]]:
    u_id = tok.special_ids["<|user|>"]
    a_id = tok.special_ids["<|assistant|>"]
    e_id = tok.special_ids["<|end|>"]
    ids: list[int] = []
    mask: list[int] = []
    for role, text in turns:
        prefix = a_id if role == "assistant" else u_id
        body = tok.encode(text.strip())
        seg = [prefix] + body + [e_id]
        if len(ids) + len(seg) > max_len:
            break
        ids.extend(seg)
        if role == "assistant":
            mask.extend([0] + [1] * len(body) + [1])
        else:
            mask.extend([0] * len(seg))
    return ids, mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v24")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--skip-public", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer.load(args.tokenizer)
    tok.save(out / "tokenizer.json")

    convs: list[list[tuple[str, str]]] = []
    convs.extend(gen_diverse_file_ops(rng, 1000))
    convs.extend(gen_diverse_python_agent(rng, 1200))
    convs.extend(gen_standalone_code_no_tools(rng, 1200))
    convs.extend(gen_diverse_websites(rng, 600))
    convs.extend(gen_diverse_server_ssh_devops(rng, 800))
    convs.extend(gen_diverse_skills_and_compaction(rng, 700))
    convs.extend(gen_balanced_chat_hindi_abstention(rng, 800))
    print(f"[sft-v24] Procedural Harness + standalone code examples: {len(convs)}", flush=True)

    if not args.skip_public:
        convs.extend(load_public_sft_datasets())

    rng.shuffle(convs)
    val_n = min(1200, max(200, len(convs) // 35))
    val_convs = convs[:val_n]
    train_convs = convs[val_n:]

    def write_split(split_convs: list[list[tuple[str, str]]], bin_path: Path, mask_path: Path) -> tuple[int, int]:
        all_ids: list[int] = []
        all_mask: list[int] = []
        kept = 0
        for c in split_convs:
            ids, mask = encode_conversation(tok, c, max_len=2048)
            if sum(mask) >= 4:
                all_ids.extend(ids)
                all_mask.extend(mask)
                kept += 1
        np.asarray(all_ids, dtype=np.uint16).tofile(bin_path)
        np.asarray(all_mask, dtype=np.uint8).tofile(mask_path)
        return kept, len(all_ids)

    tr_n, tr_tok = write_split(train_convs, out / "train.bin", out / "train_mask.bin")
    va_n, va_tok = write_split(val_convs, out / "val.bin", out / "val_mask.bin")
    stats = {
        "train_examples": tr_n,
        "train_tokens": tr_tok,
        "val_examples": va_n,
        "val_tokens": va_tok,
        "vocab_size": tok.vocab_size,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[sft-v24] DONE -> {out}: train={tr_n} ({tr_tok/1e6:.2f}M tok), val={va_n} ({va_tok/1e6:.2f}M tok)", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = int(e.code or 0)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
