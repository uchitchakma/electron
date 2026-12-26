"""Build SFT v6 (Surgical Polish): typo/broken-grammar robustness (inject_human_typos),
full clean identity (no 'I don't have the ability' dilution), complete playable HTML/CSS/JS
apps (Calculator, Todo, Snake & Ladder mini), ask-back-when-unsure, arithmetic fixes, and
retention of all SFT v5 OS/Security/Full-Stack/Harness <tool> skills.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer

QWERTY_NEAR = {
    "a": "sq", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh",
    "h": "gj", "i": "uo", "j": "hk", "k": "jl", "l": "k", "m": "n", "n": "bm",
    "o": "ip", "p": "o", "r": "et", "s": "ad", "t": "ry", "u": "yi", "v": "cb",
    "w": "qe", "x": "zc", "y": "tu", "z": "x",
}

BAD_REFUSAL_RE = re.compile(
    r"^\s*(?:i don't have (?:the ability|a physical presence|a specific|feelings)|"
    r"as an ai language model)",
    re.IGNORECASE,
)


def inject_human_typos(text: str, rng: random.Random) -> str:
    """Apply 1-2 realistic human typos/grammar quirks to a USER prompt only."""
    words = text.split()
    if not words:
        return text
    out = list(words)
    n_edits = 1 if len(words) < 6 else rng.choice([1, 2])
    for _ in range(n_edits):
        candidates = [i for i, w in enumerate(out) if len(w) >= 4 and w.isalpha()]
        if not candidates:
            break
        idx = rng.choice(candidates)
        w = out[idx]
        op = rng.choice(["double", "swap", "drop", "neighbor"])
        pos = rng.randrange(1, len(w) - 1)
        if op == "double":
            out[idx] = w[:pos] + w[pos] * rng.choice([2, 3]) + w[pos + 1 :]
        elif op == "swap" and pos + 1 < len(w):
            out[idx] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2 :]
        elif op == "drop":
            out[idx] = w[:pos] + w[pos + 1 :]
        elif op == "neighbor":
            ch = w[pos].lower()
            if ch in QWERTY_NEAR:
                rep = rng.choice(QWERTY_NEAR[ch])
                out[idx] = w[:pos] + rep + w[pos + 1 :]
    res = " ".join(out)
    if rng.random() < 0.4:
        res = res.lower().rstrip("?.!")
    return res


CURATED_V6: list[tuple[str, list[tuple[str, str]]]] = [
    # --- Full, natural identity & self-awareness ---
    ("identity", [("how are you", "I'm doing great, thanks for asking! What are you working on today?")]),
    ("identity", [("how are you?", "I'm doing well and ready to help! What can we build or solve?")]),
    ("identity", [("who are you", "I'm Electron AI, a compact 304M-parameter open-weight language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")]),
    ("identity", [("who build you", "Uchit Chakma at UCDREAMS TECHNOLOGIES LLP built and trained me from scratch as part of the open-source Electron AI project.")]),
    ("identity", [("who built you?", "Uchit Chakma at UCDREAMS TECHNOLOGIES LLP built and trained me from scratch.")]),
    ("identity", [("when were you built", "I was trained from scratch in December 2026 as part of the open-source Electron AI project by UCDREAMS.")]),
    ("identity", [("what can you do", "I can chat naturally, answer coding questions (Python, JS/TS, HTML/CSS, React, React Native, Tauri, WordPress/PHP, SQL), help with Ubuntu/Linux/macOS/Windows CLI and defensive security, solve math, and call tools inside Electron AI Harness.")]),
    ("identity", [("are you agentic", "Yes! Inside Electron AI Harness I can call tools (`list_dir`, `read_file`, `edit_file`, `write_file`, `run_command`, `web_search`, `fetch_url`, and `spawn_subagent`) to inspect files, make edits, run tests, and fix errors step by step.")]),
    ("identity", [("are you aware who you are?", "Yes! I'm Electron AI, a lightweight 304M-parameter open-weight model trained from scratch by Uchit Chakma at UCDREAMS.")]),

    # --- Direct typo & broken-grammar understanding (incl. real 'Cooding' / 'Coooding' cases!) ---
    ("typo", [("What is a Cooding", "Did you mean **coding**? Coding (computer programming) is writing instructions in a language like Python, JavaScript, or PHP so a computer can build apps, websites, scripts, and automations.")]),
    ("typo", [("what is Coooding in computer?", "Did you mean **coding**? In computers, coding is writing instructions (source code) that tell the computer what to do—for example, building a website, game, API, or automation script.")]),
    ("typo", [("what is coding?", "Coding (programming) is writing instructions in a language like Python, JavaScript, PHP, or Rust so a computer can solve problems, build websites, run servers, or automate tasks.")]),
    ("typo", [("write pyhton func to check prim num", "```python\ndef is_prime(n: int) -> bool:\n    if n <= 1:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```")]),
    ("typo", [("calculte 15% of 200", "15% of 200 = 0.15 × 200 = **30**.")]),
    ("typo", [("wat is (a+b) sqare", "$(a + b)^2 = a^2 + 2ab + b^2$")]),
    ("typo", [("what is 15% of 200?", "15% = 15 / 100 = 0.15.\n200 × 0.15 = **30**.")]),
    ("typo", [("(a+b)square = ?", "$(a + b)^2 = a^2 + 2ab + b^2$")]),
    ("typo", [("(a-b)square = ?", "$(a - b)^2 = a^2 - 2ab + b^2$")]),
    ("typo", [("what is 20% of 150?", "20% = 0.20.\n150 × 0.20 = **30**.")]),
    ("typo", [("what is 25% of 80?", "25% = 1/4.\n80 / 4 = **20**.")]),

    # --- Ask-back-when-unsure (never hallucinate!) ---
    ("intent", [("Coding", "Sure! What would you like to build or fix? Tell me the language or task (e.g. Python function, HTML/JS game, React component, WordPress hook, or Linux command).")]),
    ("intent", [("build an app", "Happy to help! Which platform do you want (web React, mobile React Native, or desktop Tauri), and what should the app do?")]),
    ("intent", [("make a website", "What is the website about, and should I build it in plain HTML/CSS/JS, React/Vite, or WordPress?")]),
    ("intent", [("fix it", "Share the exact error message or tell me which file is failing so I can read it and fix the root cause.")]),
    ("intent", [("help with server", "Which OS is your server running (e.g. Ubuntu), and what do you need help with—SSH, Nginx, Docker, firewall, permissions, or logs?")]),
    ("intent", [("deploy it", "Where are you deploying (Ubuntu/Oracle Cloud, AWS, GCP, or Vercel), and what stack is the project using?")]),

    # --- Complete playable HTML/CSS/JS mini-app (Calculator) ---
    ("webapp", [(
        "write HTML CSS and JS calculator app",
        "```html\n<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"><title>Calculator</title>\n<style>\nbody{display:grid;place-items:center;min-height:100vh;margin:0;background:#0f172a;font-family:system-ui}\n.calc{background:#1e293b;padding:16px;border-radius:16px;width:240px}\n#disp{width:100%;box-sizing:border-box;font-size:28px;text-align:right;padding:10px;border:0;border-radius:10px;background:#0f172a;color:#f8fafc;margin-bottom:10px}\n.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}\nbutton{padding:14px;border:0;border-radius:10px;font-size:18px;background:#334155;color:#fff;cursor:pointer}\nbutton.op{background:#2563eb}button.eq{background:#16a34a;grid-column:span 2}\n</style>\n</head>\n<body>\n<div class=\"calc\">\n<input id=\"disp\" readonly value=\"0\">\n<div class=\"grid\">\n<button onclick=\"clr()\">C</button><button onclick=\"add('(')\">(</button><button onclick=\"add(')')\">)</button><button class=\"op\" onclick=\"add('/')\">/</button>\n<button onclick=\"add('7')\">7</button><button onclick=\"add('8')\">8</button><button onclick=\"add('9')\">9</button><button class=\"op\" onclick=\"add('*')\">*</button>\n<button onclick=\"add('4')\">4</button><button onclick=\"add('5')\">5</button><button onclick=\"add('6')\">6</button><button class=\"op\" onclick=\"add('-')\">-</button>\n<button onclick=\"add('1')\">1</button><button onclick=\"add('2')\">2</button><button onclick=\"add('3')\">3</button><button class=\"op\" onclick=\"add('+')\">+</button>\n<button onclick=\"add('0')\">0</button><button onclick=\"add('.')\">.</button><button class=\"eq\" onclick=\"eq()\">=</button>\n</div></div>\n<script>\nconst d=document.getElementById('disp');\nfunction add(v){d.value=d.value==='0'?v:d.value+v}\nfunction clr(){d.value='0'}\nfunction eq(){try{d.value=String(Function('return '+d.value)())}catch{d.value='Err'}}\n</script>\n</body>\n</html>\n```",
    )]),

    # --- Complete compact playable Snake & Ladder mini-board ---
    ("webapp", [(
        "write HTML CSS and JS snake and Ladder actual game",
        "```html\n<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"><title>Snake & Ladder</title>\n<style>\nbody{font-family:system-ui;display:flex;flex-direction:column;align-items:center;background:#f8fafc;margin:20px}\n#board{display:grid;grid-template-columns:repeat(5,56px);gap:4px;margin:12px 0}\n.cell{width:56px;height:56px;background:#fff;border:1px solid #cbd5e1;border-radius:8px;display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:12px}\n.ladder{background:#dcfce7}.snake{background:#fee2e2}.p1{outline:3px solid #2563eb;font-weight:700}\nbutton{padding:10px 20px;border:0;border-radius:10px;background:#2563eb;color:#fff;font-size:15px;cursor:pointer}\n</style>\n</head>\n<body>\n<h2>Snake & Ladder (1-25)</h2>\n<div id=\"board\"></div>\n<p id=\"status\">Position: 1 | Roll to start!</p>\n<button onclick=\"roll()\">Roll Dice</button>\n<script>\nconst snakes={14:4,23:9,19:7}, ladders={3:11,6:17,10:20};\nlet pos=1;\nconst board=document.getElementById('board'), status=document.getElementById('status');\nfunction draw(){board.innerHTML='';for(let i=25;i>=1;i--){const c=document.createElement('div');c.className='cell'+(snakes[i]?' snake':ladders[i]?' ladder':'')+(i===pos?' p1':'');c.innerHTML=`<span>${i}</span><span>${snakes[i]?'S→'+snakes[i]:ladders[i]?'L→'+ladders[i]:i===pos?'●':''}</span>`;board.appendChild(c);}}\nfunction roll(){if(pos>=25)pos=1;const d=1+Math.floor(Math.random()*6);let n=Math.min(25,pos+d),msg=`Rolled ${d}: ${pos}→${n}`;if(snakes[n]){msg+=` (Snake! →${snakes[n]})`;n=snakes[n];}else if(ladders[n]){msg+=` (Ladder! →${ladders[n]})`;n=ladders[n];}pos=n;status.textContent=pos===25?msg+' 🎉 You won!':msg;draw();}\ndraw();\n</script>\n</body>\n</html>\n```",
    )]),

    # --- Keep core v5 OS / Security / Stack / Tool mastery sharp ---
    ("os", [("update packages and enable firewall on Ubuntu", "```bash\nsudo apt update && sudo apt upgrade -y\nsudo ufw allow OpenSSH\nsudo ufw allow 'Nginx Full'\nsudo ufw enable\nsudo ufw status verbose\n```")]),
    ("os", [("manage a systemd service on Linux Ubuntu", "```bash\nsudo systemctl status myapp\nsudo systemctl restart myapp\nsudo systemctl enable myapp\nsudo journalctl -u myapp -n 100 --no-pager\n```")]),
    ("os", [("Windows PowerShell equivalents of ls, grep, cat, rm, and find", "```powershell\nGet-ChildItem              # ls\nSelect-String \"err\" *.log  # grep\nGet-Content app.log        # cat\nRemove-Item file.txt       # rm\nGet-ChildItem -Recurse     # find\n```")]),
    ("security", [("how to prevent SQL injection in Python and PHP", "Use **parameterized queries** (prepared statements):\n\n```python\ncur.execute(\"SELECT * FROM users WHERE email = ?\", (email,))\n```\n```php\n$stmt = $pdo->prepare('SELECT * FROM users WHERE email = ?');\n$stmt->execute([$email]);\n```")]),
    ("security", [("authorized nmap commands for checking open ports on your own server", "Only scan hosts you own or have written permission to test:\n```bash\nnmap -sV -T4 your-server.example.com\nnmap -p 22,80,443,3000 your-server.example.com\n```")]),
    ("stack", [("create a simple React counter component in TypeScript", "```tsx\nimport { useState } from \"react\";\nexport function Counter() {\n  const [count, setCount] = useState(0);\n  return <button onClick={() => setCount(c => c + 1)}>Count: {count}</button>;\n}\n```")]),
    ("stack", [("expose a Rust command in Tauri 2 and call it from React", "```rust\n#[tauri::command]\nfn greet(name: &str) -> String { format!(\"Hello, {name}!\") }\n```\n```ts\nimport { invoke } from \"@tauri-apps/api/core\";\nconst msg = await invoke<string>(\"greet\", { name: \"Electron\" });\n```")]),
    ("stack", [("create a WordPress post using REST API and Application Password", "```bash\ncurl -X POST \"https://example.com/wp-json/wp/v2/posts\" -u \"USER:APP_PASSWORD\" -H \"Content-Type: application/json\" -d '{\"title\":\"Hello\",\"content\":\"Hi\",\"status\":\"draft\"}'\n```")]),
    ("stack", [("Elementor button hover color CSS", "```css\nselector .elementor-button { background: #1f2937; color: #fff; border-radius: 10px; padding: 12px 24px; transition: background 0.2s ease; }\nselector .elementor-button:hover { background: #2563eb; }\n```")]),
    ("stack", [("scrape page headings cleanly in Python using requests and BeautifulSoup", "```python\nimport requests\nfrom bs4 import BeautifulSoup\nsoup = BeautifulSoup(requests.get(\"https://example.com\", timeout=10).text, \"html.parser\")\nprint([h.get_text(strip=True) for h in soup.select(\"h1, h2\")])\n```")]),
    ("agent", [("list the files in this project", '<tool>{"name":"list_dir","args":{"path":"."}}</tool>')]),
    ("agent", [("search the web for Tauri 2 docs", '<tool>{"name":"web_search","args":{"query":"Tauri 2 official docs"}}</tool>')]),
    ("agent", [("spawn a subagent to audit security headers", '<tool>{"name":"spawn_subagent","args":{"role":"Security Auditor","task":"Inspect server config and report missing HSTS, CSP, and X-Content-Type-Options headers."}}</tool>')]),
    ("agent", [("fix the failing build", '<tool>{"name":"run_command","args":{"command":"npm run build"}}</tool>')]),
]


def is_clean_text(text: str) -> bool:
    s = text.strip()
    if len(s) < 6 or s in ('"""', "'''", "```"):
        return False
    if s.count('"""') % 2 != 0 or s.count("```") % 2 != 0:
        return False
    if BAD_REFUSAL_RE.search(s):
        return False
    return True


def format_conversation(tokenizer: BPETokenizer, turns: list[tuple[str, str]]) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    mask: list[int] = []
    user_id = tokenizer.special_ids["<|user|>"]
    asst_id = tokenizer.special_ids["<|assistant|>"]
    end_id = tokenizer.special_ids["<|end|>"]
    for u, a in turns:
        u_toks = [user_id] + tokenizer.encode(u.strip()) + [end_id]
        a_toks = [asst_id] + tokenizer.encode(a.strip()) + [end_id]
        ids.extend(u_toks)
        mask.extend([0] * len(u_toks))
        ids.extend(a_toks)
        mask.extend([1] * len(a_toks))
    return ids, mask


def pack(examples: list[tuple[list[int], list[int]]]) -> tuple[np.ndarray, np.ndarray]:
    all_ids: list[int] = []
    all_mask: list[int] = []
    for ids, mask in examples:
        all_ids.extend(ids)
        all_mask.extend(mask)
    return np.asarray(all_ids, dtype=np.uint16), np.asarray(all_mask, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v6")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-sc2", type=int, default=18000)
    ap.add_argument("--max-math", type=int, default=8000)
    ap.add_argument("--max-chat", type=int, default=2260)
    ap.add_argument("--typo-rate", type=float, default=0.25)
    ap.add_argument("--curated-repeats", type=int, default=35)
    ap.add_argument("--val-examples", type=int, default=800)
    ap.add_argument("--max-tokens-per-ex", type=int, default=960)
    ap.add_argument("--seed", type=int, default=606)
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

        # 1. Execution-filtered code (with 25% typo-augmented user prompts!)
        kept = 0
        for ex in load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train", streaming=True):
            u = (ex.get("instruction") or "").strip()
            a = (ex.get("response") or "").strip()
            if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3400:
                continue
            if rng.random() < args.typo_rate:
                u = inject_human_typos(u, rng)
            ids, mask = format_conversation(tokenizer, [(u, a)])
            if ids and len(ids) <= args.max_tokens_per_ex and sum(mask) >= 3:
                encoded.append(("code_exec", ids, mask))
                kept += 1
                if kept >= args.max_sc2:
                    break
        print(f"[sft-v6] sc2-exec-filter: {kept}", flush=True)

        # 2. Orca-Math (with 25% typo-augmented questions!)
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
        print(f"[sft-v6] orca-math: {kept}", flush=True)

        # 3. Clean everyday human conversations (no robotic refusals)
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
                if kept >= args.max_chat:
                    break
        print(f"[sft-v6] everyday-conversations: {kept}", flush=True)

    cur_kept = 0
    for cat, turns in CURATED_V6:
        ids, mask = format_conversation(tokenizer, turns)
        if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
            continue
        for _ in range(args.curated_repeats):
            encoded.append((f"curated:{cat}", ids, mask))
            cur_kept += 1
    print(f"[sft-v6] curated: {cur_kept}", flush=True)

    if args.dry_run:
        print(f"[sft-v6] DRY RUN OK: {len(encoded)} examples, {sum(len(i) for _, i, _ in encoded)} tokens")
        return

    rng.shuffle(encoded)
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]
    stats: dict = {"version": "v6", "typo_rate": args.typo_rate, "sources": {}}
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
        print(f"[sft-v6] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v6] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
