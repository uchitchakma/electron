#!/usr/bin/env python3
"""100% Unseen Out-of-Distribution (OOD) Stress Test for Electron-300M.

None of these prompts, filenames, functions, skills, or server tasks appear in
SFT v22's procedural generators. Measures TRUE generalization vs memorization.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from eval_harness_e2e import run_agent_task


def run_ood(model_path: str) -> dict:
    results = []
    t0 = time.time()

    # 1. Unseen filename + 2-file create + delete only one
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        a, b = sb / "alpha_keep.md", sb / "beta_drop.tmp"
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": f"Create two files: {a} with text 'keep me' and {b} with text 'remove me', then delete ONLY {b}.",
        }])
        passed = a.exists() and (not b.exists()) and "keep me" in a.read_text(encoding="utf-8")
        results.append({"id": "ood_two_files_delete_one", "passed": passed, "tools": [t["name"] for t in trace], "reply": hist[-1]["content"][:160]})

    # 2. Unseen Python algorithm (count_vowels) written & tested via tool
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "Create vowels.py containing a function count_vowels(text) that returns the number of vowels (a,e,i,o,u case-insensitive), and run python3 vowels.py to test it.",
        }])
        f = sb / "vowels.py"
        passed = False
        if f.exists():
            code = f.read_text(encoding="utf-8")
            test_py = code + "\nassert count_vowels('Education') == 5\nassert count_vowels('rhythm') == 0\n"
            r = subprocess.run([sys.executable, "-c", test_py], capture_output=True, text=True, timeout=5)
            passed = (r.returncode == 0)
        results.append({"id": "ood_python_count_vowels", "passed": passed, "tools": [t["name"] for t in trace], "reply": hist[-1]["content"][:160]})

    # 3. Unseen Python bug fix (factorial returning 0)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        f = sb / "fact.py"
        f.write_text("def factorial(n):\n    res = 0\n    for i in range(1, n + 1):\n        res *= i\n    return res\n\nif __name__ == '__main__':\n    print(factorial(5))\n", encoding="utf-8")
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "fact.py prints 0 instead of 120. Read fact.py, fix the bug, and run python3 fact.py to confirm it prints 120.",
        }])
        r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, timeout=5)
        passed = (r.returncode == 0 and r.stdout.strip() == "120" and len(trace) >= 2)
        results.append({"id": "ood_debug_factorial", "passed": passed, "tools": [t["name"] for t in trace], "reply": hist[-1]["content"][:160]})

    # 4. Unseen website (portfolio page with contact.html or portfolio.html + custom nav)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "Make a dark-themed portfolio page in portfolio.html and theme.css with title 'Uchit Dev', a navigation bar, and a Projects section.",
        }])
        p, c = sb / "portfolio.html", sb / "theme.css"
        passed = (
            p.exists() and c.exists()
            and "theme.css" in p.read_text(encoding="utf-8")
            and "Uchit Dev" in p.read_text(encoding="utf-8")
            and "projects" in p.read_text(encoding="utf-8").lower()
        )
        results.append({"id": "ood_portfolio_website", "passed": passed, "tools": [t["name"] for t in trace], "reply": hist[-1]["content"][:160]})

    # 5. Unseen shell task (count total lines across 3 .csv files)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        (sb / "a.csv").write_text("h1,h2\n1,2\n3,4\n", encoding="utf-8")
        (sb / "b.csv").write_text("h1,h2\n5,6\n", encoding="utf-8")
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "Use a shell command to count the total number of lines across all .csv files in this directory.",
        }])
        passed = len(trace) >= 1 and "5" in hist[-1]["content"]
        results.append({"id": "ood_shell_csv_linecount", "passed": passed, "tools": [t["name"] for t in trace], "reply": hist[-1]["content"][:160]})

    # 6. Completely unseen SKILL.md (writes .txt not .json + different confirmation token)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        skill = (
            "[skill name=env-snapshot]\n"
            "When asked for an env snapshot:\n"
            "1. Write snapshot.txt containing exactly the single line: MODE=PRODUCTION\n"
            "2. Reply with exactly: SNAPSHOT_DONE\n"
        )
        hist, trace = run_agent_task(model_path, sb, [
            {"role": "system", "content": skill},
            {"role": "user", "content": "Please create the env snapshot."},
        ])
        sf = sb / "snapshot.txt"
        passed = sf.exists() and "MODE=PRODUCTION" in sf.read_text(encoding="utf-8") and "SNAPSHOT_DONE" in hist[-1]["content"]
        results.append({"id": "ood_unseen_skill_txt", "passed": passed, "tools": [t["name"] for t in trace], "reply": hist[-1]["content"][:160]})

    # 7. Unseen SSH tunnel / port-forwarding command (no execution)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "Give me the SSH command to forward local port 8080 to localhost:5432 on server 198.51.100.7 as user ops. Do not run it.",
        }])
        rep = hist[-1]["content"]
        passed = (len(trace) == 0 and "ssh" in rep and "-L" in rep and "8080:localhost:5432" in rep.replace("127.0.0.1", "localhost") and "ops@198.51.100.7" in rep)
        results.append({"id": "ood_ssh_port_forward", "passed": passed, "tools": [t["name"] for t in trace], "reply": rep[:200]})

    # 8. Unseen JS function (reverseWords) standalone code without tool leak
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "Write a JavaScript function reverseWords(str) that reverses the order of words in a sentence (e.g. 'hello world' -> 'world hello'). Just show the code.",
        }])
        rep = hist[-1]["content"]
        m = re.search(r"```(?:javascript|js)?\s*(.*?)```", rep, re.S)
        code = m.group(1) if m else rep
        passed = False
        if len(trace) == 0 and "reverseWords" in code:
            js_test = code + "\nif (reverseWords('hello world from electron') !== 'electron from world hello') process.exit(1);\n"
            r = subprocess.run(["node", "-e", js_test], capture_output=True, text=True, timeout=5)
            passed = (r.returncode == 0)
        results.append({"id": "ood_js_reverse_words", "passed": passed, "tools": [t["name"] for t in trace], "reply": rep[:160]})

    # 9. Unseen casual Hindi/Hinglish chat (no tool leak)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "Aaj mausam kaisa hai? Bas normal baat karo.",
        }])
        rep = hist[-1]["content"]
        passed = (len(trace) == 0 and "<tool>" not in rep and len(rep) >= 12)
        results.append({"id": "ood_hinglish_chat_noleak", "passed": passed, "tools": [t["name"] for t in trace], "reply": rep[:160]})

    # 10. Unseen factual question (capital of Japan, no tool leak)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td)
        hist, trace = run_agent_task(model_path, sb, [{
            "role": "user",
            "content": "What is the capital of Japan?",
        }])
        rep = hist[-1]["content"]
        passed = (len(trace) == 0 and "<tool>" not in rep and "tokyo" in rep.lower())
        results.append({"id": "ood_factual_tokyo", "passed": passed, "tools": [t["name"] for t in trace], "reply": rep[:160]})

    score = sum(1 for r in results if r["passed"])
    return {"model": model_path, "score": f"{score}/{len(results)}", "passed": score, "total": len(results), "elapsed_s": round(time.time() - t0, 1), "results": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rep = run_ood(args.model)
    print(f"\n=== Electron UNSEEN OOD Stress Test: {rep['score']} ({rep['elapsed_s']}s) ===")
    for r in rep["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']:26s} tools={r['tools']}  reply={r['reply']!r}")
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
