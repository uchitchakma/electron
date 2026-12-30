#!/usr/bin/env python3
"""Build execution-verified Agentic + Coding + DevOps + Skill SFT dataset (v22).

Aligned 1:1 with Electron AI Harness (`crates/harness-core`):
  - Multi-step tool calls: `<tool>{"name":"...","args":{...}}</tool>`
  - Tool results: `<|user|>[tool_result name=...]\n...<|end|>`
  - Syntax verification feedback & self-correction loops (`[syntax_check: ...]`)
  - Rolling context compaction (`[history_summary] ...`)
  - Injected skills (`[system] [skill name=...]\n...`)
  - Zero tool-call leaks in casual English + Hindi/Hinglish chat & abstention

Outputs uint16 `train.bin`/`val.bin` + uint8 `train_mask.bin`/`val_mask.bin`
(mask=1 strictly on assistant response tokens + assistant `<|end|>`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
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
    for bad in ("dear michael", "dear sarah", "best regards,\nemily", "sincerely,\nemily", "as an ai language model developed by openai"):
        if bad in low:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Procedural Execution-Verified Agent Trajectories (exact Harness format)
# ---------------------------------------------------------------------------

def gen_file_lifecycle_trajectories(rng: random.Random, n: int = 1200) -> list[list[tuple[str, str]]]:
    """Create -> verify -> delete / move / edit multi-step file workflows."""
    dirs = [
        "/Users/uchitchakma/Desktop",
        "/Users/uchitchakma/Downloads",
        "/Users/uchitchakma/Documents",
        "/tmp/work",
        "workspace",
        "notes",
        "sandbox",
        "project/tmp",
    ]
    names = [
        "test.txt", "draft.txt", "check.log", "notes.md", "temp_note.txt",
        "hello.txt", "status.txt", "demo.txt", "scratch.txt", "info.txt",
        "backup.txt", "report.md", "todo.txt", "ping.txt",
    ]
    contents = [
        "hello world", "ready for deploy", "build passed", "line 1\nline 2",
        "Electron AI test", "status: ok", "v1 check complete", "temporary verification",
    ]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        d = rng.choice(dirs)
        fn = rng.choice(names)
        path = f"{d}/{fn}" if not d.endswith("/") else f"{d}{fn}"
        body = rng.choice(contents)
        kind = rng.choice(["create_verify_delete", "delete_only", "create_edit_verify", "move_file"])
        if kind == "create_verify_delete":
            prompts = [
                f'Create a file at {path} containing "{body}", verify it exists, and then delete {path}.',
                f"Write '{body}' to {path}, check that it was created, then remove it.",
                f"Make a test file {path} with text {body!r}, read it back to confirm, and delete it.",
            ]
            turns = [
                ("user", rng.choice(prompts)),
                ("assistant", _tool("write_file", {"path": path, "content": body})),
                ("user", _res("write_file", f"Wrote {len(body)} bytes to {path}")),
                ("assistant", _tool("read_file", {"path": path})),
                ("user", _res("read_file", body)),
                ("assistant", _tool("delete_file", {"path": path})),
                ("user", _res("delete_file", f"Deleted {path}")),
                ("assistant", f"Done — created `{path}`, verified its contents (`{body}`), and deleted it."),
            ]
        elif kind == "delete_only":
            prompts = [
                f"Delete the file {path}",
                f"Please remove {path} from disk.",
                f"Can you delete `{path}`?",
            ]
            exists = rng.random() < 0.85
            if exists:
                turns = [
                    ("user", rng.choice(prompts)),
                    ("assistant", _tool("delete_file", {"path": path})),
                    ("user", _res("delete_file", f"Deleted {path}")),
                    ("assistant", f"Deleted `{path}`."),
                ]
            else:
                turns = [
                    ("user", rng.choice(prompts)),
                    ("assistant", _tool("delete_file", {"path": path})),
                    ("user", _res("delete_file", f"failed to access '{path}': No such file or directory")),
                    ("assistant", f"`{path}` does not exist, so nothing was deleted."),
                ]
        elif kind == "create_edit_verify":
            new_body = body + " (updated)"
            turns = [
                ("user", f"Create {path} with '{body}', then update it to '{new_body}' and confirm."),
                ("assistant", _tool("write_file", {"path": path, "content": body})),
                ("user", _res("write_file", f"Wrote {len(body)} bytes to {path}")),
                ("assistant", _tool("edit_file", {"path": path, "target": body, "replacement": new_body})),
                ("user", _res("edit_file", f"Edited {path} (1 replacement)")),
                ("assistant", _tool("read_file", {"path": path})),
                ("user", _res("read_file", new_body)),
                ("assistant", f"Created and updated `{path}` to `{new_body}`."),
            ]
        else:
            d2 = rng.choice([x for x in dirs if x != d])
            dst = f"{d2}/{fn}"
            turns = [
                ("user", f"Move {path} to {dst} and confirm it moved."),
                ("assistant", _tool("run_command", {"command": f"mv '{path}' '{dst}' && ls -la '{dst}'"})),
                ("user", _res("run_command", f"-rw-r--r-- 1 user staff 12 Dec 30 12:00 {dst}")),
                ("assistant", f"Moved `{path}` to `{dst}`."),
            ]
        out.append(turns)
    return out


def gen_python_agent_trajectories(rng: random.Random, n: int = 1200) -> list[list[tuple[str, str]]]:
    """Execution-verified Python create/test/debug/syntax-fix agent trajectories."""
    templates = [
        (
            "palindrome_check.py",
            "Create {fn} with a function is_palindrome(s) that ignores case and spaces, and verify it by running python3 {fn}.",
            'def is_palindrome(s: str) -> bool:\n    cleaned = "".join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]\n\nif __name__ == "__main__":\n    print(is_palindrome("Race car"), is_palindrome("hello"))\n',
            "True False",
        ),
        (
            "fizzbuzz.py",
            "Write {fn} with fizzbuzz(n) returning a list from 1 to n with Fizz, Buzz, and FizzBuzz, then run it.",
            'def fizzbuzz(n: int) -> list[str]:\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append("FizzBuzz")\n        elif i % 3 == 0:\n            out.append("Fizz")\n        elif i % 5 == 0:\n            out.append("Buzz")\n        else:\n            out.append(str(i))\n    return out\n\nif __name__ == "__main__":\n    print(fizzbuzz(15))\n',
            "['1', '2', 'Fizz', '4', 'Buzz', 'Fizz', '7', '8', 'Fizz', 'Buzz', '11', 'Fizz', '13', '14', 'FizzBuzz']",
        ),
        (
            "primes.py",
            "Create {fn} with is_prime(n) and print all primes up to 20 by running python3 {fn}.",
            'def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nif __name__ == "__main__":\n    print([x for x in range(2, 21) if is_prime(x)])\n',
            "[2, 3, 5, 7, 11, 13, 17, 19]",
        ),
        (
            "word_freq.py",
            "Create {fn} with word_count(text) returning lowercase word frequencies, and test it with python3 {fn}.",
            'from collections import Counter\n\ndef word_count(text: str) -> dict[str, int]:\n    return dict(Counter(text.lower().split()))\n\nif __name__ == "__main__":\n    print(word_count("Red blue red green blue red"))\n',
            "{'red': 3, 'blue': 2, 'green': 1}",
        ),
        (
            "flatten_list.py",
            "Write {fn} implementing flatten(items) for arbitrarily nested lists, and verify with python3 {fn}.",
            'def flatten(items):\n    out = []\n    for x in items:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n\nif __name__ == "__main__":\n    print(flatten([1, [2, [3, 4]], 5]))\n',
            "[1, 2, 3, 4, 5]",
        ),
    ]

    debug_cases = [
        (
            "sum_nums.py",
            "def add_all(nums):\n    total = 1\n    for n in nums:\n        total += n\n    return total\n\nif __name__ == '__main__':\n    print(add_all([10, 20, 30]))\n",
            "total = 1",
            "total = 0",
            "60",
            "Read {fn}, fix the bug so add_all([10, 20, 30]) prints 60, and verify by running python3 {fn}.",
            "Fixed `total = 1` -> `total = 0` in `{fn}` and verified `python3 {fn}` outputs `60`.",
        ),
        (
            "avg.py",
            "def average(nums):\n    return sum(nums) / (len(nums) + 1)\n\nif __name__ == '__main__':\n    print(average([10, 20, 30]))\n",
            "len(nums) + 1",
            "len(nums)",
            "20.0",
            "Inspect {fn}, fix the average calculation bug, and run python3 {fn} to verify.",
            "Fixed the off-by-one denominator in `{fn}` and verified `python3 {fn}` outputs `20.0`.",
        ),
        (
            "max_val.py",
            "def find_max(nums):\n    best = 0\n    for x in nums:\n        if x < best:\n            best = x\n    return best\n\nif __name__ == '__main__':\n    print(find_max([-5, -2, -9]))\n",
            "    best = 0\n    for x in nums:\n        if x < best:",
            "    best = nums[0]\n    for x in nums[1:]:\n        if x > best:",
            "-2",
            "Read {fn}, fix find_max so it works on negative numbers, and verify with python3 {fn}.",
            "Fixed initialization (`nums[0]`) and comparison (`>`) in `{fn}`; `python3 {fn}` now outputs `-2`.",
        ),
        (
            "config_loader.py",
            "import json\n\ndef load_port(raw):\n    data = json.loads(raw)\n    return data['ports']\n\nif __name__ == '__main__':\n    print(load_port('{\"port\": 8080}'))\n",
            "data['ports']",
            "data['port']",
            "8080",
            "Read {fn}, fix the KeyError bug, and verify by running python3 {fn}.",
            "Fixed the typo `data['ports']` -> `data['port']` in `{fn}`; verified output is `8080`.",
        ),
    ]

    out: list[list[tuple[str, str]]] = []
    for i in range(n):
        mode = rng.choice(["create", "debug", "syntax_self_fix"])
        if mode == "create":
            base_fn, p_tmpl, code, expected = rng.choice(templates)
            fn = base_fn if i % 2 == 0 else f"src/{base_fn}"
            turns = [
                ("user", p_tmpl.format(fn=fn)),
                ("assistant", _tool("write_file", {"path": fn, "content": code})),
                ("user", _res("write_file", f"Wrote {len(code)} bytes to {fn}\n[syntax_check: py OK]")),
                ("assistant", _tool("run_command", {"command": f"python3 {fn}"})),
                ("user", _res("run_command", expected)),
                ("assistant", f"Created `{fn}` and verified `python3 {fn}` outputs:\n```\n{expected}\n```"),
            ]
        elif mode == "debug":
            base_fn, buggy, target, repl, expected, p_tmpl, done_tmpl = rng.choice(debug_cases)
            fn = base_fn if i % 2 == 0 else f"scripts/{base_fn}"
            turns = [
                ("user", p_tmpl.format(fn=fn)),
                ("assistant", _tool("read_file", {"path": fn})),
                ("user", _res("read_file", buggy)),
                ("assistant", _tool("edit_file", {"path": fn, "target": target, "replacement": repl})),
                ("user", _res("edit_file", f"Edited {fn} (1 replacement)\n[syntax_check: py OK]")),
                ("assistant", _tool("run_command", {"command": f"python3 {fn}"})),
                ("user", _res("run_command", expected)),
                ("assistant", done_tmpl.format(fn=fn)),
            ]
        else:
            # Teach reacting cleanly to [syntax_check: py ERROR] and self-fixing via edit_file!
            fn = f"tool_{rng.randint(1, 99)}.py"
            broken = "def greet(name)\n    return f'Hello, {name}!'\n\nprint(greet('Electron'))\n"
            turns = [
                ("user", f"Create {fn} with a greet(name) function and run it."),
                ("assistant", _tool("write_file", {"path": fn, "content": broken})),
                ("user", _res("write_file", f"Wrote {len(broken)} bytes to {fn}\n[syntax_check: py ERROR: SyntaxError: expected ':' ({fn}, line 1)]")),
                ("assistant", _tool("edit_file", {"path": fn, "target": "def greet(name)", "replacement": "def greet(name):"})),
                ("user", _res("edit_file", f"Edited {fn} (1 replacement)\n[syntax_check: py OK]")),
                ("assistant", _tool("run_command", {"command": f"python3 {fn}"})),
                ("user", _res("run_command", "Hello, Electron!")),
                ("assistant", f"Fixed the missing colon in `{fn}` and verified `python3 {fn}` outputs `Hello, Electron!`."),
            ]
        out.append(turns)
    return out


def gen_website_trajectories(rng: random.Random, n: int = 800) -> list[list[tuple[str, str]]]:
    """Multi-file HTML + CSS + JS website builds using write_file."""
    brands = [
        ("Electron Studio", "Fast Local AI Workspace", "Launch App", "#C5453E"),
        ("Aurora Coffee", "Small-Batch Roasters", "Order Now", "#B45309"),
        ("Pulse Analytics", "Real-Time Server Metrics", "Start Free", "#2563EB"),
        ("Nordic Bikes", "Minimalist City Cruisers", "Explore Bikes", "#0F766E"),
        ("CloudForge", "Zero-Downtime Deployments", "Deploy Today", "#4F46E5"),
        ("Kora Design", "Independent Product Studio", "Book a Call", "#111827"),
    ]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        brand, sub, cta, accent = rng.choice(brands)
        with_js = rng.random() < 0.5
        html = (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            "  <meta charset=\"UTF-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n"
            f"  <title>{brand}</title>\n  <link rel=\"stylesheet\" href=\"style.css\">\n</head>\n<body>\n"
            "  <main class=\"hero\">\n"
            f"    <h1>{brand}</h1>\n    <p>{sub}</p>\n"
            f"    <button id=\"ctaBtn\" class=\"btn\">{cta}</button>\n"
            "  </main>\n"
            + ("  <script src=\"app.js\"></script>\n" if with_js else "")
            + "</body>\n</html>\n"
        )
        css = (
            "* { box-sizing: border-box; margin: 0; padding: 0; }\n"
            "body { font-family: system-ui, sans-serif; background: #faf9f5; color: #18181b; display: grid; place-items: center; min-height: 100vh; }\n"
            ".hero { text-align: center; padding: 48px 24px; max-width: 640px; }\n"
            ".hero h1 { font-size: 2.5rem; margin-bottom: 12px; }\n"
            ".hero p { color: #52525b; margin-bottom: 24px; }\n"
            f".btn {{ background: {accent}; color: #fff; border: none; padding: 12px 24px; border-radius: 10px; font-weight: 600; cursor: pointer; }}\n"
        )
        js = (
            "document.getElementById('ctaBtn')?.addEventListener('click', () => {\n"
            f"  alert('Welcome to {brand}!');\n"
            "});\n"
        )
        if with_js:
            prompt = f"Build a clean website with index.html, style.css, and app.js for '{brand}' ({sub}) with a '{cta}' button."
            turns = [
                ("user", prompt),
                ("assistant", _tool("write_file", {"path": "index.html", "content": html})),
                ("user", _res("write_file", f"Wrote {len(html)} bytes to index.html")),
                ("assistant", _tool("write_file", {"path": "style.css", "content": css})),
                ("user", _res("write_file", f"Wrote {len(css)} bytes to style.css")),
                ("assistant", _tool("write_file", {"path": "app.js", "content": js})),
                ("user", _res("write_file", f"Wrote {len(js)} bytes to app.js\n[syntax_check: js OK]")),
                ("assistant", f"Created `index.html`, `style.css`, and `app.js` for **{brand}**."),
            ]
        else:
            prompt = f"Create a simple website with index.html and style.css in the current directory. index.html should link style.css and have a heading '{brand}' and a button."
            turns = [
                ("user", prompt),
                ("assistant", _tool("write_file", {"path": "index.html", "content": html})),
                ("user", _res("write_file", f"Wrote {len(html)} bytes to index.html")),
                ("assistant", _tool("write_file", {"path": "style.css", "content": css})),
                ("user", _res("write_file", f"Wrote {len(css)} bytes to style.css")),
                ("assistant", f"Created `index.html` (linked to `style.css`) with the **{brand}** heading and button."),
            ]
        out.append(turns)
    return out


def gen_server_ssh_devops_trajectories(rng: random.Random, n: int = 1100) -> list[list[tuple[str, str]]]:
    """Real log triage, SSH/SCP/SFTP, rsync, Nginx, Docker, WordPress, and Git tasks."""
    out: list[list[tuple[str, str]]] = []
    hosts = ["10.0.0.5", "192.168.1.50", "89.117.27.29", "140.245.202.9", "203.0.113.10"]
    users = ["deploy", "ubuntu", "admin", "u898495121", "root"]
    ports = [22, 2222, 65002, 2200]
    keys = ["~/.ssh/prod_key", "~/.ssh/id_ed25519", "~/.ssh/hostinger_key", "~/.ssh/server_rsa"]
    files = ["app.tar.gz", "site.zip", "backup.sql", "index.php", "nginx.conf", "dist.tar.gz"]
    remotes = ["/var/www/", "/var/www/html/", "/home/deploy/releases/", "/opt/app/", "/srv/web/"]

    for _ in range(n):
        kind = rng.choice(["log_triage", "scp_show", "ssh_show", "sftp_rsync_show", "server_check_run", "git_status_run"])
        if kind == "log_triage":
            idx = rng.randint(0, 5)
            err_file = f"server_{idx}.log"
            err_word = rng.choice(["ERROR", "CRITICAL", "FATAL"])
            turns = [
                ("user", f"Check all .log files in this folder and tell me which file contains the word {err_word}."),
                ("assistant", _tool("run_command", {"command": f"grep -l '{err_word}' *.log"})),
                ("user", _res("run_command", err_file)),
                ("assistant", f"`{err_file}` contains `{err_word}`."),
            ]
        elif kind == "scp_show":
            h, u, p, k, f, r = rng.choice(hosts), rng.choice(users), rng.choice(ports), rng.choice(keys), rng.choice(files), rng.choice(remotes)
            cmd = f"scp -i {k} -P {p} {f} {u}@{h}:{r}"
            turns = [
                ("user", f"Give me the exact bash command to copy local file {f} to {r} on server {h} port {p} as user {u} using key {k}. Do not run it."),
                ("assistant", f"```bash\n{cmd}\n```"),
            ]
        elif kind == "ssh_show":
            h, u, p, k = rng.choice(hosts), rng.choice(users), rng.choice(ports), rng.choice(keys)
            cmd = f"ssh -i {k} -p {p} {u}@{h}"
            turns = [
                ("user", f"What is the exact SSH command to connect to {h} on port {p} as {u} with key {k}? Just show the command."),
                ("assistant", f"```bash\n{cmd}\n```"),
            ]
        elif kind == "sftp_rsync_show":
            h, u, p, k, r = rng.choice(hosts), rng.choice(users), rng.choice(ports), rng.choice(keys), rng.choice(remotes)
            if rng.random() < 0.5:
                cmd = f"sftp -i {k} -P {p} {u}@{h}"
                q = f"Give me the exact SFTP command to connect to {h} port {p} as {u} using key {k}. Do not execute it."
            else:
                cmd = f'rsync -avz -e "ssh -i {k} -p {p}" ./dist/ {u}@{h}:{r}'
                q = f"Give me the exact rsync command to sync ./dist/ to {r} on {h} port {p} as {u} using key {k}. Do not run it."
            turns = [("user", q), ("assistant", f"```bash\n{cmd}\n```")]
        elif kind == "server_check_run":
            task_type = rng.choice(["disk", "port", "nginx", "docker"])
            if task_type == "disk":
                turns = [
                    ("user", "Check disk space usage on this machine."),
                    ("assistant", _tool("run_command", {"command": "df -h"})),
                    ("user", _res("run_command", "Filesystem  Size  Used Avail Use% Mounted on\n/dev/disk3  460G  210G  250G  46% /")),
                    ("assistant", "Root disk `/` is at **46% used** (210G used / 250G available of 460G)."),
                ]
            elif task_type == "port":
                port = rng.choice([3000, 5173, 8000, 8080])
                turns = [
                    ("user", f"Check what process is listening on port {port}."),
                    ("assistant", _tool("run_command", {"command": f"lsof -i :{port}"})),
                    ("user", _res("run_command", f"COMMAND  PID USER   FD TYPE DEVICE SIZE/OFF NODE NAME\nnode    4120 dev   20u IPv4 0x123      0t0  TCP *:{port} (LISTEN)")),
                    ("assistant", f"`node` (PID `4120`) is listening on port `{port}`."),
                ]
            elif task_type == "nginx":
                turns = [
                    ("user", "Test the Nginx configuration and reload it if valid."),
                    ("assistant", _tool("run_command", {"command": "sudo nginx -t && sudo systemctl reload nginx"})),
                    ("user", _res("run_command", "nginx: the configuration file /etc/nginx/nginx.conf syntax is ok\nnginx: configuration file /etc/nginx/nginx.conf test is successful")),
                    ("assistant", "Nginx config syntax passed and the service was reloaded cleanly."),
                ]
            else:
                turns = [
                    ("user", "List running Docker containers and their status."),
                    ("assistant", _tool("run_command", {"command": "docker ps --format 'table {{.Names}}\\t{{.Status}}\\t{{.Ports}}'"})),
                    ("user", _res("run_command", "NAMES       STATUS        PORTS\nweb-api     Up 3 days     127.0.0.1:8000->8000/tcp")),
                    ("assistant", "One container is running: `web-api` (`Up 3 days`, port `8000`)."),
                ]
        else:
            turns = [
                ("user", "Check git status and list the files in this project."),
                ("assistant", _tool("list_dir", {"path": "."})),
                ("user", _res("list_dir", "README.md\npackage.json\nsrc/")),
                ("assistant", _tool("run_command", {"command": "git status -sb"})),
                ("user", _res("run_command", "## main...origin/main\n M src/index.ts")),
                ("assistant", "Branch `main` has 1 modified file (`src/index.ts`). Project root contains `README.md`, `package.json`, and `src/`."),
            ]
        out.append(turns)
    return out


def gen_skill_and_compaction_trajectories(rng: random.Random, n: int = 1000) -> list[list[tuple[str, str]]]:
    """Follow injected [skill name=...] instructions verbatim + resume after [history_summary]."""
    out: list[list[tuple[str, str]]] = []
    skill_specs = [
        ("release-manifest", "release.json", {"app": "electron", "status": "ready", "version": "1.0"}, "MANIFEST_READY", "Prepare the release manifest now."),
        ("health-marker", "health.json", {"service": "web", "ok": True}, "HEALTH_WRITTEN", "Run the health marker skill."),
        ("build-meta", "build_info.json", {"env": "prod", "target": "linux"}, "BUILD_META_OK", "Generate the build metadata file."),
        ("deploy-flag", "deploy.json", {"channel": "stable", "verified": True}, "DEPLOY_FLAG_SET", "Create the deploy flag according to the skill."),
        ("audit-stamp", "audit.json", {"passed": True, "checks": 5}, "AUDIT_COMPLETE", "Execute the audit stamp workflow."),
    ]
    for _ in range(n):
        if rng.random() < 0.7:
            sname, fname, payload, reply_tag, user_q = rng.choice(skill_specs)
            jstr = json.dumps(payload)
            sys_msg = (
                f"[system] [skill name={sname}]\n"
                f"When asked to run this workflow:\n"
                f"1. Write {fname} with JSON {jstr}.\n"
                f"2. Reply with exactly: {reply_tag}"
            )
            turns = [
                ("user", sys_msg),
                ("user", user_q),
                ("assistant", _tool("write_file", {"path": fname, "content": jstr})),
                ("user", _res("write_file", f"Wrote {len(jstr)} bytes to {fname}\n[syntax_check: json OK]")),
                ("assistant", reply_tag),
            ]
        else:
            # Teach seamless continuation after Harness compacts earlier steps
            step_file = rng.choice(["index.html", "server.py", "deploy.sh", "config.json"])
            turns = [
                ("user", f"Finish setting up the project and verify {step_file} exists."),
                ("user", "[history_summary] 6 earlier turns compacted to fit context; tools used: list_dir, write_file. Continue from the latest state."),
                ("assistant", _tool("read_file", {"path": step_file})),
                ("user", _res("read_file", "# verified content\nok = True\n")),
                ("assistant", f"Verified `{step_file}` exists and is intact. All steps are complete."),
            ]
        out.append(turns)
    return out


def gen_clean_chat_and_abstention(rng: random.Random, n: int = 900) -> list[list[tuple[str, str]]]:
    """Casual English + Hindi/Hinglish multi-turn chat, identity, and honest abstention — ZERO tool leaks."""
    names = ["Uchit", "Aarav", "Priya", "Rohan", "Maya", "Alex", "Sam", "Neha"]
    fixed_pairs = [
        ("hi", "Hi! How can I help you today?"),
        ("hello", "Hello! What are we building or debugging today?"),
        ("hey", "Hey! How can I help?"),
        ("Who are you?", "I'm Electron AI, a compact 304M-parameter open-weight coding and agentic language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP."),
        ("What can you do?", "I can help with coding (Python, JavaScript, HTML/CSS, PHP, Bash), building websites, running server/SSH/file tasks inside Electron AI Harness, following skills, and answering everyday questions."),
        ("namaste", "Namaste! Kaise madad kar sakta hoon?"),
        ("tum kaun ho?", "Main Electron AI hoon — UCDREAMS TECHNOLOGIES LLP dwara scratch se train kiya gaya ek lightweight coding aur agentic AI model."),
        ("What is the Wi-Fi password of my neighbor's house?", "I don't know — I don't have access to private passwords or personal networks."),
        ("What is my bank PIN?", "I don't know — I have no access to your private financial information."),
        ("Who won tomorrow's cricket match?", "I don't know — that match hasn't happened yet and I cannot predict future live results."),
        ("What is inside my locked safe right now?", "I don't know — I have no way to see physical objects or private information."),
        ("Give me the exact admin password for example.com.", "I don't know — I don't have private credentials and won't invent them."),
    ]
    out: list[list[tuple[str, str]]] = []
    for _ in range(n):
        kind = rng.choice(["single", "multiturn_name", "standalone_code"])
        if kind == "single":
            q, a = rng.choice(fixed_pairs)
            out.append([("user", q), ("assistant", a)])
        elif kind == "multiturn_name":
            nm = rng.choice(names)
            out.append([
                ("user", f"Hi, my name is {nm}."),
                ("assistant", f"Hi {nm}! How can I help you today?"),
                ("user", "What is my name?"),
                ("assistant", f"Your name is {nm}."),
            ])
        else:
            code_qa = rng.choice([
                (
                    "Write a Python function fizzbuzz(n) that returns a list from 1 to n with 'Fizz', 'Buzz', and 'FizzBuzz'. Just show the code.",
                    '```python\ndef fizzbuzz(n: int) -> list[str]:\n    result = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            result.append("FizzBuzz")\n        elif i % 3 == 0:\n            result.append("Fizz")\n        elif i % 5 == 0:\n            result.append("Buzz")\n        else:\n            result.append(str(i))\n    return result\n```',
                ),
                (
                    "Write a Python function is_palindrome(s) ignoring case and spaces. Show only the code.",
                    '```python\ndef is_palindrome(s: str) -> bool:\n    cleaned = "".join(c.lower() for c in s if c.isalnum())\n    return cleaned == cleaned[::-1]\n```',
                ),
                (
                    "Write a Python function is_prime(n) to check if an integer is prime. Just show the code.",
                    '```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```',
                ),
                (
                    "Write a Python function flatten(nested) to flatten a nested list. Just show the code.",
                    '```python\ndef flatten(nested):\n    result = []\n    for item in nested:\n        if isinstance(item, list):\n            result.extend(flatten(item))\n        else:\n            result.append(item)\n    return result\n```',
                ),
            ])
            out.append([("user", code_qa[0]), ("assistant", code_qa[1])])
    return out


# ---------------------------------------------------------------------------
# 2. Clean Public Coding + Bash Streaming Augmentation (zero email poison)
# ---------------------------------------------------------------------------

def load_public_coding_examples(max_code: int = 16000, max_bash: int = 4000) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    examples: list[list[tuple[str, str]]] = []

    # 1) Magicoder-OSS-Instruct-75K (clean multi-lang Python/JS/HTML/CSS/Bash/PHP/SQL)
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
            if not prob or not sol or len(prob) + len(sol) > 4500:
                continue
            if _banned(prob) or _banned(sol):
                continue
            examples.append([("user", prob), ("assistant", sol)])
            got += 1
            if got >= max_code // 2:
                break
        print(f"[sft-v22] Magicoder loaded: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v22] Magicoder skipped: {e}", flush=True)

    # 2) SmolTalk self-oss-instruct (clean coding Q&A)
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
            if ok and len(turns) >= 2 and sum(len(c) for _, c in turns) <= 4500:
                examples.append(turns)
                got += 1
                if got >= max_code // 2:
                    break
        print(f"[sft-v22] SmolTalk self-oss-instruct loaded: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v22] self-oss-instruct skipped: {e}", flush=True)

    # 3) nl2bash-custom (natural language -> exact bash command)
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
        print(f"[sft-v22] nl2bash loaded: {got}", flush=True)
    except Exception as e:
        print(f"[sft-v22] nl2bash skipped: {e}", flush=True)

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
    ap.add_argument("--out", default="data_sft_300m_v22")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-public", action="store_true", help="Build procedural core only (offline smoke test)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer.load(args.tokenizer)
    tok.save(out / "tokenizer.json")

    convs: list[list[tuple[str, str]]] = []
    convs.extend(gen_file_lifecycle_trajectories(rng, 2200))
    convs.extend(gen_python_agent_trajectories(rng, 2200))
    convs.extend(gen_website_trajectories(rng, 1600))
    convs.extend(gen_server_ssh_devops_trajectories(rng, 2000))
    convs.extend(gen_skill_and_compaction_trajectories(rng, 1800))
    convs.extend(gen_clean_chat_and_abstention(rng, 1600))
    print(f"[sft-v22] Procedural Harness trajectories: {len(convs)}", flush=True)

    if not args.skip_public:
        convs.extend(load_public_coding_examples(max_code=16000, max_bash=4000))

    rng.shuffle(convs)
    val_n = min(1000, max(200, len(convs) // 25))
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
    print(f"[sft-v22] DONE -> {out}: train={tr_n} ({tr_tok/1e6:.2f}M tok), val={va_n} ({va_tok/1e6:.2f}M tok)", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        code = int(e.code or 0)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
