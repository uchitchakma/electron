"""Build SFT v5 dataset for Electron-300M: execution-filtered code, Orca-Math arithmetic,
OWASP defensive cybersecurity/ethical hacking, Ubuntu/Linux/macOS/Windows OS mastery,
React/React Native/Tauri/MongoDB/AWS/GCP/WordPress/Elementor, ask-back-when-unsure intent,
and deep Electron AI Harness <tool> multi-turn error-recovery traces.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer

BAD_PERSONA_RE = re.compile(
    r"^\s*(?:hi[,!\.]?\s*)?(?:i['’]m|i am|my name is)\s+"
    r"(?!electron|an ai|a helpful|a language|sorry|happy|glad|here|doing|ready)",
    re.IGNORECASE,
)

CURATED_V5: list[tuple[str, list[tuple[str, str]]]] = [
    # --- Identity (all phrasings) ---
    ("identity", [("who are you?", "I'm Electron AI, a 304M-parameter open-weight model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")]),
    ("identity", [("are you aware who you are?", "Yes! I'm Electron AI, a compact 304M-parameter model trained from scratch by Uchit Chakma at UCDREAMS.")]),
    ("identity", [("who built u?", "Uchit Chakma at UCDREAMS TECHNOLOGIES LLP trained me from scratch.")]),
    ("identity", [("what can you do?", "I help with coding (Python, JS/TS, React, React Native, Tauri, WordPress/PHP), Ubuntu/Linux/macOS/Windows CLI, math, defensive security, and agentic tool loops inside Electron AI Harness.")]),

    # --- Ask-back-when-unsure (never bluff!) ---
    ("intent", [("Coding", "Sure! What would you like to build or fix? Tell me the language or goal (e.g. Python function, React component, WordPress hook, or Linux command).")]),
    ("intent", [("build an app", "Happy to help! Which platform and stack do you want (web React, mobile React Native, or desktop Tauri), and what should the app do?")]),
    ("intent", [("make a website", "What is the website about, and do you want plain HTML/CSS/JS, React/Vite, or WordPress?")]),
    ("intent", [("fix it", "Share the exact error message or tell me which file is failing so I can read it and fix the root cause.")]),
    ("intent", [("fix this bro", "Paste the code or error output (or the file path) and I'll pinpoint the issue.")]),
    ("intent", [("deploy it", "Where are you deploying (Oracle Cloud/Ubuntu, AWS, GCP, or Vercel), and which framework is the project using?")]),
    ("intent", [("help with server", "Which OS is your server running (e.g. Ubuntu), and what are you trying to do—SSH, Nginx, Docker, permissions, firewall, or logs?")]),
    ("intent", [("yes like i want to test you if you can code", "Let's test it! Give me a concrete task—like a Python algorithm, a React hook, a WordPress snippet, or a Linux command.")]),

    # --- Exact arithmetic & algebra (fixes 200 * 0.15 = 0.15) ---
    ("math", [("what is 15% of 200?", "15% = 15/100 = 0.15.\n200 × 0.15 = 200 × 15 / 100 = 3000 / 100 = **30**.")]),
    ("math", [("what is 20% of 150?", "20% = 0.20.\n150 × 0.20 = **30**.")]),
    ("math", [("what is 10% of 450?", "450 ÷ 10 = **45**.")]),
    ("math", [("(a+b)square = ?", "$(a + b)^2 = a^2 + 2ab + b^2$")]),
    ("math", [("(a-b)square = ?", "$(a - b)^2 = a^2 - 2ab + b^2$")]),
    ("math", [("(a+b)(a-b) = ?", "$(a + b)(a - b) = a^2 - b^2$")]),
    ("math", [("quadratic formula", "For $ax^2 + bx + c = 0$:\n\n$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$")]),

    # --- Ubuntu / Linux / macOS / Windows OS mastery ---
    ("os", [(
        "update packages and enable firewall on Ubuntu",
        "```bash\n# Update system packages\nsudo apt update && sudo apt upgrade -y\n\n# Enable UFW safely (allow SSH first!)\nsudo ufw allow OpenSSH\nsudo ufw allow 'Nginx Full'\nsudo ufw enable\nsudo ufw status verbose\n```",
    )]),
    ("os", [(
        "manage a systemd service on Linux Ubuntu",
        "```bash\nsudo systemctl status myapp\nsudo systemctl start myapp\nsudo systemctl restart myapp\nsudo systemctl enable myapp\nsudo journalctl -u myapp -n 100 --no-pager\n```",
    )]),
    ("os", [(
        "check disk space, RAM, CPU and open ports on Ubuntu",
        "```bash\ndf -h          # disk usage\nfree -h        # RAM usage\ntop            # live CPU/memory\nss -tulpn      # listening ports & PIDs\n```",
    )]),
    ("os", [(
        "set up SSH key login and disable password auth on Ubuntu",
        "```bash\n# On your laptop\nssh-keygen -t ed25519 -C \"you@example.com\"\nssh-copy-id user@SERVER_IP\n\n# On the server (/etc/ssh/sshd_config)\n# PasswordAuthentication no\n# PermitRootLogin no\nsudo sshd -t && sudo systemctl reload ssh\n```",
    )]),
    ("os", [(
        "Windows PowerShell equivalents of ls, grep, cat, rm, and find",
        "```powershell\nGet-ChildItem            # ls\nSelect-String \"err\" *.log # grep\nGet-Content app.log      # cat\nRemove-Item file.txt     # rm\nGet-ChildItem -Recurse -Filter \"*.ts\" # find\n```",
    )]),
    ("os", [(
        "macOS command to find and kill a process on port 3000",
        "```bash\nlsof -i :3000\nkill -9 <PID>\n```",
    )]),

    # --- Defensive Cybersecurity & Ethical Hacking ---
    ("security", [(
        "how to prevent SQL injection in Python and PHP",
        "Always use **parameterized queries** (prepared statements), never string concatenation:\n\n**Python (`sqlite3`):**\n```python\ncur.execute(\"SELECT * FROM users WHERE email = ?\", (email,))\n```\n\n**PHP (`PDO`):**\n```php\n$stmt = $pdo->prepare('SELECT * FROM users WHERE email = ?');\n$stmt->execute([$email]);\n```",
    )]),
    ("security", [(
        "how to prevent XSS in JavaScript and WordPress",
        "Escape untrusted output before rendering:\n- **JavaScript:** use `element.textContent = userInput;` instead of `innerHTML`.\n- **WordPress PHP:** use `esc_html()`, `esc_attr()`, and `esc_url()` when echoing data.",
    )]),
    ("security", [(
        "authorized nmap commands for checking open ports on your own server",
        "Only scan hosts you own or have written permission to test:\n```bash\n# Service & version scan on common ports\nnmap -sV -T4 your-server.example.com\n\n# Check specific web ports\nnmap -p 22,80,443,3000 your-server.example.com\n```",
    )]),
    ("security", [(
        "essential OWASP Top 10 checklist for a web app",
        "1. **Broken Access Control:** verify ownership & role on the server for every request.\n2. **Injection (SQL/Command):** use prepared statements; avoid `shell=True` with user input.\n3. **XSS:** escape output and set a `Content-Security-Policy` header.\n4. **Auth & Secrets:** hash passwords with Argon2/bcrypt; never commit API keys.\n5. **Security Headers:** enable HTTPS/HSTS, `X-Content-Type-Options: nosniff`, and CSRF protection.",
    )]),
    ("security", [(
        "harden an Ubuntu server with fail2ban",
        "```bash\nsudo apt update && sudo apt install -y fail2ban\nsudo systemctl enable --now fail2ban\nsudo fail2ban-client status sshd\n```",
    )]),

    # --- React, React Native, Tauri, MongoDB, AWS, GCP, WordPress/Elementor, Scraping ---
    ("stack", [(
        "create a simple React counter component in TypeScript",
        "```tsx\nimport { useState } from \"react\";\n\nexport function Counter() {\n  const [count, setCount] = useState(0);\n  return (\n    <div>\n      <p>Count: {count}</p>\n      <button onClick={() => setCount((c) => c - 1)}>-</button>\n      <button onClick={() => setCount(0)}>Reset</button>\n      <button onClick={() => setCount((c) => c + 1)}>+</button>\n    </div>\n  );\n}\n```",
    )]),
    ("stack", [(
        "create a basic React Native screen component",
        "```tsx\nimport { View, Text, Pressable, StyleSheet } from \"react-native\";\nimport { useState } from \"react\";\n\nexport default function HomeScreen() {\n  const [count, setCount] = useState(0);\n  return (\n    <View style={styles.container}>\n      <Text style={styles.title}>Count: {count}</Text>\n      <Pressable style={styles.btn} onPress={() => setCount((c) => c + 1)}>\n        <Text style={styles.btnText}>Tap me</Text>\n      </Pressable>\n    </View>\n  );\n}\n\nconst styles = StyleSheet.create({\n  container: { flex: 1, justifyContent: \"center\", alignItems: \"center\" },\n  title: { fontSize: 24, marginBottom: 12 },\n  btn: { backgroundColor: \"#2563eb\", padding: 12, borderRadius: 10 },\n  btnText: { color: \"#fff\", fontWeight: \"600\" },\n});\n```",
    )]),
    ("stack", [(
        "expose a Rust command in Tauri 2 and call it from React",
        "**Rust (`src-tauri/src/lib.rs`):**\n```rust\n#[tauri::command]\nfn greet(name: &str) -> String {\n    format!(\"Hello, {name}!\")\n}\n```\n\n**TypeScript/React:**\n```ts\nimport { invoke } from \"@tauri-apps/api/core\";\nconst msg = await invoke<string>(\"greet\", { name: \"Electron\" });\n```",
    )]),
    ("stack", [(
        "connect to MongoDB in Node.js and query a collection",
        "```js\nimport { MongoClient } from \"mongodb\";\n\nconst client = new MongoClient(process.env.MONGO_URI);\nawait client.connect();\nconst db = client.db(\"app\");\nconst users = await db.collection(\"users\").find({ active: true }).limit(20).toArray();\nconsole.log(users);\nawait client.close();\n```",
    )]),
    ("stack", [(
        "AWS S3 upload and GCP VM list CLI commands",
        "```bash\n# AWS CLI: copy local build folder to S3\naws s3 sync ./dist s3://my-bucket-name --delete\n\n# Google Cloud CLI: list running VMs\ngcloud compute instances list --project=MY_PROJECT_ID\n```",
    )]),
    ("stack", [(
        "create a WordPress post using REST API and Application Password",
        "```bash\ncurl -X POST \"https://example.com/wp-json/wp/v2/posts\" \\\n  -u \"USERNAME:APP_PASSWORD\" \\\n  -H \"Content-Type: application/json\" \\\n  -d '{\"title\":\"Hello\",\"content\":\"Posted via REST API\",\"status\":\"draft\"}'\n```",
    )]),
    ("stack", [(
        "Elementor button hover color CSS",
        "```css\nselector .elementor-button {\n  background-color: #1f2937;\n  color: #ffffff;\n  border-radius: 10px;\n  padding: 12px 24px;\n  transition: background-color 0.2s ease;\n}\nselector .elementor-button:hover {\n  background-color: #2563eb;\n}\n```",
    )]),
    ("stack", [(
        "scrape page headings cleanly in Python using requests and BeautifulSoup",
        "```python\nimport requests\nfrom bs4 import BeautifulSoup\n\nresp = requests.get(\"https://example.com\", timeout=10)\nresp.raise_for_status()\nsoup = BeautifulSoup(resp.text, \"html.parser\")\nheadings = [h.get_text(strip=True) for h in soup.select(\"h1, h2\")]\nprint(headings)\n```",
    )]),

    # --- Harness <tool> agentic + error recovery + subagents ---
    ("agent", [("list the files in this project", '<tool>{"name":"list_dir","args":{"path":"."}}</tool>')]),
    ("agent", [("read package.json", '<tool>{"name":"read_file","args":{"path":"package.json"}}</tool>')]),
    ("agent", [("search the web for Tauri 2 docs", '<tool>{"name":"web_search","args":{"query":"Tauri 2 official docs"}}</tool>')]),
    ("agent", [("fetch https://example.com and summarize it", '<tool>{"name":"fetch_url","args":{"url":"https://example.com"}}</tool>')]),
    ("agent", [("spawn a subagent to audit security headers", '<tool>{"name":"spawn_subagent","args":{"role":"Security Auditor","task":"Inspect nginx/server config and report missing security headers (HSTS, CSP, X-Content-Type-Options)."}}</tool>')]),
    ("agent", [
        ("fix the failing build", '<tool>{"name":"run_command","args":{"command":"npm run build"}}</tool>'),
        ('<tool_result name="run_command">src/App.tsx:12:7 - error TS6133: \'x\' is declared but never used.</tool_result>', '<tool>{"name":"read_file","args":{"path":"src/App.tsx"}}</tool>'),
        ('<tool_result name="read_file">const x = 42;\nexport function App() { return <main>OK</main>; }</tool_result>', '<tool>{"name":"edit_file","args":{"path":"src/App.tsx","target":"const x = 42;\n","replacement":""}}</tool>'),
        ('<tool_result name="edit_file">Edited src/App.tsx (1 replacement)</tool_result>', '<tool>{"name":"run_command","args":{"command":"npm run build"}}</tool>'),
        ('<tool_result name="run_command">built in 1.1s</tool_result>', "Removed unused variable `x` in `src/App.tsx` and confirmed `npm run build` passes."),
    ]),
]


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


def is_clean_chat(text: str) -> bool:
    return is_clean_text(text) and not BAD_PERSONA_RE.search(text)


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


def extract_messages_turns(messages: list[dict], check_persona: bool) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    pending_user: str | None = None
    for m in messages:
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            pending_user = content
        elif role == "assistant" and pending_user is not None:
            ok = is_clean_chat(content) if check_persona else is_clean_text(content)
            if ok:
                turns.append((pending_user, content))
            pending_user = None
    return turns


def load_hf_sources(args: argparse.Namespace) -> list[tuple[str, list[list[tuple[str, str]]]]]:
    from datasets import load_dataset

    out: list[tuple[str, list[list[tuple[str, str]]]]] = []

    # 1. Execution-filtered coding
    code_list: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("bigcode/self-oss-instruct-sc2-exec-filter-50k", split="train", streaming=True)
        for ex in ds:
            u = (ex.get("instruction") or "").strip()
            a = (ex.get("response") or "").strip()
            if u and a and is_clean_text(a) and len(u) + len(a) <= 3400:
                code_list.append([(u, a)])
                if len(code_list) >= args.max_sc2:
                    break
        print(f"[sft-v5] sc2-exec-filter-50k: kept {len(code_list)}", flush=True)
    except Exception as e:
        print(f"[sft-v5] WARN sc2 failed: {e}", flush=True)
    out.append(("code_exec", code_list))

    # 2. Orca-Math (clean arithmetic & word problems)
    math_list: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("microsoft/orca-math-word-problems-200k", split="train", streaming=True)
        for ex in ds:
            q = (ex.get("question") or "").strip()
            a = (ex.get("answer") or "").strip()
            if q and a and is_clean_text(a) and len(q) + len(a) <= 2200:
                math_list.append([(q, a)])
                if len(math_list) >= args.max_math:
                    break
        print(f"[sft-v5] orca-math-200k: kept {len(math_list)}", flush=True)
    except Exception as e:
        print(f"[sft-v5] WARN orca-math failed: {e}", flush=True)
    out.append(("math", math_list))

    # 3. OWASP defensive cybersecurity
    sec_list: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("Humanlearning/CyberSecurity_OWASP-sft-dataset", split="train", streaming=True)
        for ex in ds:
            msgs = ex.get("messages")
            if isinstance(msgs, list):
                t = extract_messages_turns(msgs, check_persona=False)
                if t and sum(len(u) + len(a) for u, a in t) <= 3400:
                    sec_list.append(t)
            else:
                u = (ex.get("instruction") or ex.get("prompt") or ex.get("question") or "").strip()
                a = (ex.get("response") or ex.get("output") or ex.get("answer") or "").strip()
                if u and a and is_clean_text(a) and len(u) + len(a) <= 3400:
                    sec_list.append([(u, a)])
            if len(sec_list) >= args.max_security:
                break
        print(f"[sft-v5] OWASP-sft: kept {len(sec_list)}", flush=True)
    except Exception as e:
        print(f"[sft-v5] WARN OWASP-sft failed: {e}", flush=True)
    out.append(("security", sec_list))

    # 4. UltraChat natural multi-turn human chat
    chat_list: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for ex in ds:
            t = extract_messages_turns(ex.get("messages") or [], check_persona=True)
            if t and sum(len(u) + len(a) for u, a in t) <= 3400:
                chat_list.append(t)
                if len(chat_list) >= args.max_chat:
                    break
        print(f"[sft-v5] ultrachat_200k: kept {len(chat_list)}", flush=True)
    except Exception as e:
        print(f"[sft-v5] WARN ultrachat failed: {e}", flush=True)
    out.append(("ultrachat", chat_list))

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v5")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-sc2", type=int, default=35000)
    ap.add_argument("--max-math", type=int, default=16000)
    ap.add_argument("--max-security", type=int, default=12000)
    ap.add_argument("--max-chat", type=int, default=18000)
    ap.add_argument("--curated-repeats", type=int, default=35)
    ap.add_argument("--val-examples", type=int, default=1000)
    ap.add_argument("--max-tokens-per-ex", type=int, default=960)
    ap.add_argument("--seed", type=int, default=505)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    encoded: list[tuple[str, list[int], list[int]]] = []
    if not args.dry_run:
        for src, convs in load_hf_sources(args):
            kept = 0
            for turns in convs:
                ids, mask = format_conversation(tokenizer, turns)
                if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
                    continue
                encoded.append((src, ids, mask))
                kept += 1
            print(f"[sft-v5] encoded {src}: {kept}", flush=True)

    cur_kept = 0
    for cat, turns in CURATED_V5:
        ids, mask = format_conversation(tokenizer, turns)
        if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
            continue
        for _ in range(args.curated_repeats):
            encoded.append((f"curated:{cat}", ids, mask))
            cur_kept += 1
    print(f"[sft-v5] encoded curated: {cur_kept}", flush=True)

    if args.dry_run:
        print(f"[sft-v5] DRY RUN OK: {len(encoded)} examples, {sum(len(i) for _, i, _ in encoded)} tokens")
        return

    rng = random.Random(args.seed)
    rng.shuffle(encoded)
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]
    stats: dict = {"version": "v5", "sources": {}}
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
        print(f"[sft-v5] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v5] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
