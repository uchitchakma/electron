"""Build SFT v4 dataset for Electron-300M: full-stack web, WordPress/Elementor,
Unix/Server/CLI, math, messy human intent, paraphrased identity, and Harness <tool> traces.

Targets every gap observed in live SFT v3 testing:
- Multi-language web/systems code (HTML/CSS/JS/React, PHP, SQL, Bash, Python, Java)
  via `m-a-p/CodeFeedback-Filtered-Instruction`, `TokenBender/code_instructions_122k_alpaca_style`,
  `bigcode/self-oss-instruct-sc2-exec-filter-50k`, and Python-clean `Evol-Instruct-Code-80k-v1`.
- Dedicated Math & step-by-step algebra via `meta-math/MetaMathQA` plus shorthand identities
  like `(a+b)square = ?`, `(a-b)^2`, `(a+b)(a-b)`.
- Rich paraphrased Electron AI identity (e.g. "are you aware who you are?"), casual/messy
  human prompts ("Coding", "fix this bro", "make it lighter"), and multi-turn follow-ups.
- WordPress, Elementor, WP-CLI, Nginx/Docker/systemd/Unix CLI practical examples.
- Electron AI Harness compact `<tool>{"name":"...","args":{...}}</tool>` agentic traces,
  including error-recovery turns (`run_command` fail -> `read_file` -> `edit_file` -> re-run).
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

# High-signal curated conversations covering paraphrased identity, messy human prompts,
# math shorthand, WordPress/Elementor, Unix/Server/CLI, HTML/CSS/JS, and Harness <tool> loops.
CURATED_PACK: list[tuple[str, list[tuple[str, str]]]] = [
    # --- Identity (paraphrased + casual + multi-turn) ---
    ("identity", [("who are you?", "I'm Electron AI, a 304M-parameter open-weight language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")]),
    ("identity", [("are you aware who you are?", "Yes! I'm Electron AI, a compact 304M-parameter open-weight model trained from scratch by Uchit Chakma at UCDREAMS. I help with coding, WordPress, server/CLI tasks, and everyday chat.")]),
    ("identity", [("do you know who you are", "I'm Electron AI, built from scratch by Uchit Chakma (UCDREAMS) to be a fast, lightweight coding and agentic assistant.")]),
    ("identity", [("who built u?", "Uchit Chakma at UCDREAMS TECHNOLOGIES LLP built and trained me from scratch.")]),
    ("identity", [("what model r u", "I'm Electron-300M (Electron AI), a 304M-parameter model trained from random initialization.")]),
    ("identity", [("tell me ur name", "My name is Electron AI!")]),
    ("identity", [("are u chatgpt or gemini?", "No, I'm Electron AI—an independent, compact 304M model trained from scratch by UCDREAMS.")]),
    ("identity", [("hi", "Hello! How can I help you today?"), ("are you aware who you are?", "Yes! I'm Electron AI, a lightweight 304M model trained from scratch by Uchit Chakma at UCDREAMS.")]),

    # --- Messy / vague human prompts ---
    ("intent", [("Coding", "Sure! What would you like to code? Tell me the language or task (for example: a Python function, an HTML/CSS/JS page, a WordPress hook, or a bash command) and I'll write it.")]),
    ("intent", [("yes like i want to test you if you can code", "Let's test it! Give me a concrete task—like checking if a number is prime in Python, building a small HTML/JS counter, writing a WordPress shortcode, or fixing a bash command.")]),
    ("intent", [("test u", "Ready! Ask me a coding task, a math question, a Linux/server command, or a WordPress question to test me.")]),
    ("intent", [("fix this bro", "Paste the code or error message (or tell me which file is broken) and I'll inspect it and fix the root cause.")]),
    ("intent", [("not working", "Share the exact error message or command output you're seeing so I can pinpoint the issue and give you the exact fix.")]),
    ("intent", [("hi", "Hi! What are we building today?")]),
    ("intent", [("hey", "Hey! How can I help?")]),
    ("intent", [("whatsup?", "Hey! All good—what are you working on?")]),

    # --- Shorthand math & algebra identities ---
    ("math", [("(a+b)square = ?", "$(a + b)^2 = a^2 + 2ab + b^2$")]),
    ("math", [("(a+b)^2", "$(a + b)^2 = a^2 + 2ab + b^2$")]),
    ("math", [("what is (a+b) whole square", "$(a + b)^2 = a^2 + 2ab + b^2$\n\nExample: $(2 + 3)^2 = 2^2 + 2(2)(3) + 3^2 = 4 + 12 + 9 = 25$.")]),
    ("math", [("(a-b)square = ?", "$(a - b)^2 = a^2 - 2ab + b^2$")]),
    ("math", [("(a+b)(a-b) = ?", "$(a + b)(a - b) = a^2 - b^2$")]),
    ("math", [("(a+b)^3", "$(a + b)^3 = a^3 + 3a^2b + 3ab^2 + b^3$")]),
    ("math", [("quadratic formula", "For $ax^2 + bx + c = 0$, the solutions are:\n\n$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$")]),
    ("math", [("what is 15% of 200?", "10% of 200 is 20, and 5% is 10. So 15% of 200 is **30**.")]),

    # --- WordPress, Elementor & PHP ---
    ("wordpress", [(
        "how to enqueue a stylesheet properly in WordPress?",
        "Add this to your theme's `functions.php`:\n\n```php\n<?php\nfunction mytheme_enqueue_assets() {\n    wp_enqueue_style(\n        'mytheme-style',\n        get_stylesheet_uri(),\n        array(),\n        wp_get_theme()->get('Version')\n    );\n}\nadd_action('wp_enqueue_scripts', 'mytheme_enqueue_assets');\n```\n\nAlways enqueue via `wp_enqueue_scripts` instead of hardcoding `<link>` tags in `header.php`.",
    )]),
    ("wordpress", [(
        "write a simple WordPress shortcode",
        "```php\n<?php\nfunction ucd_hello_shortcode($atts) {\n    $atts = shortcode_atts(array(\n        'name' => 'World',\n    ), $atts, 'hello');\n    return '<p>Hello, ' . esc_html($atts['name']) . '!</p>';\n}\nadd_shortcode('hello', 'ucd_hello_shortcode');\n```\n\nUse it in any post or Elementor Shortcode widget as `[hello name=\"Uchit\"]`.",
    )]),
    ("wordpress", [(
        "how to register a custom post type in WordPress",
        "```php\n<?php\nfunction ucd_register_projects_cpt() {\n    register_post_type('project', array(\n        'label'        => 'Projects',\n        'public'       => true,\n        'has_archive'  => true,\n        'show_in_rest' => true,\n        'supports'     => array('title', 'editor', 'thumbnail', 'excerpt'),\n        'rewrite'      => array('slug' => 'projects'),\n    ));\n}\nadd_action('init', 'ucd_register_projects_cpt');\n```\n\nThen go to **Settings → Permalinks** and click **Save Changes** to flush rewrite rules.",
    )]),
    ("wordpress", [(
        "Elementor button hover color CSS",
        "Add this in **Elementor → Advanced → Custom CSS** (or your child theme CSS):\n\n```css\nselector .elementor-button {\n  background-color: #1f2937;\n  color: #ffffff;\n  transition: background-color 0.2s ease, transform 0.2s ease;\n}\n\nselector .elementor-button:hover {\n  background-color: #2563eb;\n  transform: translateY(-1px);\n}\n```",
    )]),
    ("wordpress", [(
        "clear WordPress cache and plugins with WP-CLI",
        "```bash\n# Flush object cache\nwp cache flush\n\n# Flush rewrite rules\nwp rewrite flush\n\n# List active plugins\nwp plugin list --status=active\n\n# Update all plugins safely\nwp plugin update --all\n```",
    )]),
    ("wordpress", [(
        "add a custom REST API endpoint in WordPress",
        "```php\n<?php\nadd_action('rest_api_init', function () {\n    register_rest_route('electron/v1', '/ping', array(\n        'methods'             => 'GET',\n        'permission_callback' => '__return_true',\n        'callback'            => function () {\n            return array('ok' => true, 'message' => 'pong');\n        },\n    ));\n});\n```\n\nAccessible at `/wp-json/electron/v1/ping`.",
    )]),

    # --- Server, Unix & CLI ---
    ("unix", [(
        "nginx reverse proxy config for localhost app on port 3000",
        "```nginx\nserver {\n    listen 80;\n    server_name example.com;\n\n    location / {\n        proxy_pass http://127.0.0.1:3000;\n        proxy_http_version 1.1;\n        proxy_set_header Host $host;\n        proxy_set_header X-Real-IP $remote_addr;\n        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n        proxy_set_header X-Forwarded-Proto $scheme;\n        proxy_set_header Upgrade $http_upgrade;\n        proxy_set_header Connection \"upgrade\";\n    }\n}\n```\n\nTest and reload:\n```bash\nsudo nginx -t && sudo systemctl reload nginx\n```",
    )]),
    ("unix", [(
        "find what process is using port 3000 on linux or mac",
        "```bash\n# macOS / Linux (lsof)\nlsof -i :3000\n\n# Linux (ss)\nss -ltnp | grep :3000\n\n# Stop a process by PID\nkill -9 <PID>\n```",
    )]),
    ("unix", [(
        "basic linux server commands to check disk memory and logs",
        "```bash\n# Disk usage\ndf -h\n\n# RAM usage\nfree -h\n\n# Live CPU/process view\ntop\n\n# Service logs (systemd)\nsudo journalctl -u nginx -n 50 --no-pager\n\n# Check service status\nsudo systemctl status nginx\n```",
    )]),
    ("unix", [(
        "how to fix file permissions for WordPress on Linux",
        "```bash\nsudo chown -R www-data:www-data /var/www/html\nsudo find /var/www/html -type d -exec chmod 755 {} +\nsudo find /var/www/html -type f -exec chmod 644 {} +\n```\n\nNever use `chmod 777` on a production server.",
    )]),
    ("unix", [(
        "check docker containers and view logs",
        "```bash\ndocker ps -a\ndocker logs -f --tail 100 <container_name>\ndocker restart <container_name>\n```",
    )]),

    # --- Compact HTML/CSS/JS web app examples ---
    ("web", [(
        "write a clean HTML CSS JS counter app",
        "```html\n<!doctype html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"utf-8\" />\n  <title>Counter</title>\n  <style>\n    body { font-family: system-ui, sans-serif; display: grid; place-items: center; min-height: 100vh; margin: 0; background: #f8fafc; color: #0f172a; }\n    .card { background: #fff; padding: 2rem; border-radius: 16px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); text-align: center; }\n    #count { font-size: 3rem; font-weight: 700; margin: 0.5rem 0 1.25rem; }\n    button { padding: 0.6rem 1.1rem; margin: 0 0.25rem; border: 0; border-radius: 10px; background: #2563eb; color: #fff; font-size: 1rem; cursor: pointer; }\n    button.sec { background: #e2e8f0; color: #0f172a; }\n  </style>\n</head>\n<body>\n  <main class=\"card\">\n    <div id=\"count\">0</div>\n    <button class=\"sec\" onclick=\"step(-1)\">-</button>\n    <button class=\"sec\" onclick=\"setCount(0)\">Reset</button>\n    <button onclick=\"step(1)\">+</button>\n  </main>\n  <script>\n    let n = 0;\n    const el = document.getElementById('count');\n    function setCount(v) { n = v; el.textContent = n; }\n    function step(d) { setCount(n + d); }\n  </script>\n</body>\n</html>\n```",
    )]),

    # --- Electron AI Harness <tool> agentic traces (including error recovery!) ---
    ("agent", [
        ("list the files in this project", '<tool>{"name":"list_dir","args":{"path":"."}}</tool>'),
    ]),
    ("agent", [
        ("read package.json and tell me the dev script", '<tool>{"name":"read_file","args":{"path":"package.json"}}</tool>'),
    ]),
    ("agent", [
        ("search the web for Vite build tool", '<tool>{"name":"web_search","args":{"query":"Vite build tool"}}</tool>'),
    ]),
    ("agent", [
        ("fetch https://example.com and summarize it", '<tool>{"name":"fetch_url","args":{"url":"https://example.com"}}</tool>'),
    ]),
    ("agent", [
        ("run the tests and fix any failure", '<tool>{"name":"run_command","args":{"command":"pytest -q"}}</tool>'),
    ]),
    ("agent", [
        ("check git status", '<tool>{"name":"run_command","args":{"command":"git status -s"}}</tool>'),
    ]),
    ("agent", [
        ("spawn a subagent to inspect CSS contrast issues", '<tool>{"name":"spawn_subagent","args":{"role":"CSS Inspector","task":"Scan src/ for hardcoded white or black text colors that may break light/dark mode contrast."}}</tool>'),
    ]),
    ("agent", [
        ("change the title in index.html to Electron App", '<tool>{"name":"read_file","args":{"path":"index.html"}}</tool>'),
        ('<tool_result name="read_file"><title>Vite App</title></tool_result>', '<tool>{"name":"edit_file","args":{"path":"index.html","target":"<title>Vite App</title>","replacement":"<title>Electron App</title>"}}</tool>'),
        ('<tool_result name="edit_file">Edited index.html (1 replacement)</tool_result>', "Updated the `<title>` in `index.html` to `Electron App`."),
    ]),
    ("agent", [
        ("fix the failing build", '<tool>{"name":"run_command","args":{"command":"npm run build"}}</tool>'),
        ('<tool_result name="run_command">src/App.tsx:4:10 - error TS6133: \'unusedVar\' is declared but its value is never read.</tool_result>', '<tool>{"name":"read_file","args":{"path":"src/App.tsx"}}</tool>'),
        ('<tool_result name="read_file">const unusedVar = 1;\nexport default function App() { return <div>Hi</div>; }</tool_result>', '<tool>{"name":"edit_file","args":{"path":"src/App.tsx","target":"const unusedVar = 1;\n","replacement":""}}</tool>'),
        ('<tool_result name="edit_file">Edited src/App.tsx (1 replacement)</tool_result>', '<tool>{"name":"run_command","args":{"command":"npm run build"}}</tool>'),
        ('<tool_result name="run_command">built in 1.2s</tool_result>', "Removed the unused `unusedVar` in `src/App.tsx` and verified `npm run build` passes."),
    ]),

    # --- Multi-turn follow-ups ---
    ("followup", [
        ("write a hello world program in python", "```python\nprint('Hello, World!')\n```"),
        ("now in java", "```java\npublic class Main {\n    public static void main(String[] args) {\n        System.out.println(\"Hello, World!\");\n    }\n}\n```"),
        ("now in php", "```php\n<?php\necho \"Hello, World!\\n\";\n```"),
    ]),
    ("followup", [
        ("write a python function to check if a number is prime", "```python\ndef is_prime(n: int) -> bool:\n    if n <= 1:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
        ("now in javascript", "```javascript\nfunction isPrime(n) {\n  if (n <= 1) return false;\n  for (let i = 2; i * i <= n; i++) {\n    if (n % i === 0) return false;\n  }\n  return true;\n}\n```"),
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


def is_clean_chat_assistant(text: str) -> bool:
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
    ]
    for config, cap, check_persona in configs:
        if cap <= 0:
            continue
        try:
            ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True)
            kept = 0
            for ex in ds:
                turns = extract_messages_turns(ex.get("messages") or [], check_persona=check_persona)
                if not turns or sum(len(u) + len(a) for u, a in turns) > 3600:
                    continue
                out.append(turns)
                kept += 1
                if kept >= cap:
                    break
            print(f"[sft-v4] smoltalk/{config}: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v4] WARN smoltalk/{config} failed: {e}", flush=True)
    return out


def load_multilang_code(max_feedback: int, max_tokenbender: int, max_evol: int) -> list[list[tuple[str, str]]]:
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []

    if max_feedback > 0:
        try:
            ds = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
            kept = 0
            for ex in ds:
                u = (ex.get("query") or "").strip()
                a = (ex.get("answer") or "").strip()
                if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
                    continue
                out.append([(u, a)])
                kept += 1
                if kept >= max_feedback:
                    break
            print(f"[sft-v4] CodeFeedback-Filtered-Instruction: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v4] WARN CodeFeedback failed: {e}", flush=True)

    if max_tokenbender > 0:
        try:
            ds = load_dataset("TokenBender/code_instructions_122k_alpaca_style", split="train", streaming=True)
            kept = 0
            for ex in ds:
                inst = (ex.get("instruction") or "").strip()
                inp = (ex.get("input") or "").strip()
                resp = (ex.get("output") or "").strip()
                if not inst or not resp or not is_clean_text(resp):
                    continue
                u = inst if not inp else f"{inst}\n\n{inp}"
                if len(u) + len(resp) > 3600:
                    continue
                out.append([(u, resp)])
                kept += 1
                if kept >= max_tokenbender:
                    break
            print(f"[sft-v4] TokenBender/code_instructions_122k: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v4] WARN TokenBender failed: {e}", flush=True)

    if max_evol > 0:
        try:
            ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)
            kept = 0
            for ex in ds:
                u = (ex.get("instruction") or "").strip()
                a = (ex.get("output") or "").strip()
                if not u or not a or not is_clean_text(a) or len(u) + len(a) > 3600:
                    continue
                out.append([(u, a)])
                kept += 1
                if kept >= max_evol:
                    break
            print(f"[sft-v4] Evol-Instruct-Code-80k-v1: kept {kept}", flush=True)
        except Exception as e:
            print(f"[sft-v4] WARN Evol-Instruct-Code failed: {e}", flush=True)

    return out


def load_ultrachat(max_examples: int) -> list[list[tuple[str, str]]]:
    if max_examples <= 0:
        return []
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        kept = 0
        for ex in ds:
            turns = extract_messages_turns(ex.get("messages") or [], check_persona=True)
            if not turns or sum(len(u) + len(a) for u, a in turns) > 3600:
                continue
            out.append(turns)
            kept += 1
            if kept >= max_examples:
                break
        print(f"[sft-v4] ultrachat_200k: kept {kept}", flush=True)
    except Exception as e:
        print(f"[sft-v4] WARN ultrachat_200k failed: {e}", flush=True)
    return out


def load_slimorca(max_examples: int) -> list[list[tuple[str, str]]]:
    if max_examples <= 0:
        return []
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("Open-Orca/SlimOrca", split="train", streaming=True)
        kept = 0
        for ex in ds:
            conv = ex.get("conversations") or []
            mapped = []
            for m in conv:
                frm = (m.get("from") or "").lower()
                val = (m.get("value") or "").strip()
                if frm == "human":
                    mapped.append({"role": "user", "content": val})
                elif frm == "gpt":
                    mapped.append({"role": "assistant", "content": val})
            turns = extract_messages_turns(mapped, check_persona=True)
            if not turns or sum(len(u) + len(a) for u, a in turns) > 3400:
                continue
            out.append(turns)
            kept += 1
            if kept >= max_examples:
                break
        print(f"[sft-v4] Open-Orca/SlimOrca: kept {kept}", flush=True)
    except Exception as e:
        print(f"[sft-v4] WARN SlimOrca failed: {e}", flush=True)
    return out


def load_math(max_math: int) -> list[list[tuple[str, str]]]:
    if max_math <= 0:
        return []
    from datasets import load_dataset

    out: list[list[tuple[str, str]]] = []
    try:
        ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        kept = 0
        for ex in ds:
            q = (ex.get("query") or "").strip()
            a = (ex.get("response") or "").strip()
            if not q or not a or not is_clean_text(a) or len(q) + len(a) > 2200:
                continue
            out.append([(q, a)])
            kept += 1
            if kept >= max_math:
                break
        print(f"[sft-v4] meta-math/MetaMathQA: kept {kept}", flush=True)
    except Exception as e:
        print(f"[sft-v4] WARN MetaMathQA failed: {e}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v4")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-magpie", type=int, default=26000)
    ap.add_argument("--max-oss", type=int, default=10000)
    ap.add_argument("--max-ultrachat", type=int, default=20000)
    ap.add_argument("--max-slimorca", type=int, default=15000)
    ap.add_argument("--max-feedback", type=int, default=35000)
    ap.add_argument("--max-tokenbender", type=int, default=25000)
    ap.add_argument("--max-evol", type=int, default=20000)
    ap.add_argument("--max-math", type=int, default=14000)
    ap.add_argument("--curated-repeats", type=int, default=35)
    ap.add_argument("--val-examples", type=int, default=1200)
    ap.add_argument("--max-tokens-per-ex", type=int, default=960)
    ap.add_argument("--seed", type=int, default=404)
    ap.add_argument("--dry-run", action="store_true", help="Build curated-only smoke check without downloading HF datasets.")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    if args.dry_run:
        chat_convs, ultra_convs, orca_convs, code_convs, math_convs = [], [], [], [], []
    else:
        chat_convs = load_smoltalk(args.max_magpie, args.max_oss)
        ultra_convs = load_ultrachat(args.max_ultrachat)
        orca_convs = load_slimorca(args.max_slimorca)
        code_convs = load_multilang_code(args.max_feedback, args.max_tokenbender, args.max_evol)
        math_convs = load_math(args.max_math)

    curated_items: list[tuple[str, list[tuple[str, str]]]] = [
        (cat, turns) for cat, turns in CURATED_PACK for _ in range(args.curated_repeats)
    ]

    encoded: list[tuple[str, list[int], list[int]]] = []
    for src, convs in (
        ("smoltalk", chat_convs),
        ("ultrachat", ultra_convs),
        ("slimorca", orca_convs),
        ("code", code_convs),
        ("math", math_convs),
    ):
        kept = 0
        for turns in convs:
            ids, mask = format_conversation(tokenizer, turns)
            if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
                continue
            encoded.append((src, ids, mask))
            kept += 1
        print(f"[sft-v4] encoded {src}: {kept} examples", flush=True)

    cur_kept = 0
    for cat, turns in curated_items:
        ids, mask = format_conversation(tokenizer, turns)
        if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
            continue
        encoded.append((f"curated:{cat}", ids, mask))
        cur_kept += 1
    print(f"[sft-v4] encoded curated: {cur_kept} examples", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(encoded)

    if args.dry_run:
        total_toks = sum(len(ids) for _, ids, _ in encoded)
        print(f"[sft-v4] DRY RUN OK: {len(encoded)} examples, {total_toks} tokens")
        return

    assert len(encoded) > args.val_examples + 100, f"too few examples: {len(encoded)}"
    val_items = encoded[:args.val_examples]
    train_items = encoded[args.val_examples:]

    stats: dict = {"version": "v4", "template": "<|user|>...<|end|><|assistant|>...<|end|>", "sources": {}}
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
            f"[sft-v4] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens, "
            f"{mask_arr.sum()/1e6:.2f}M assistant tokens",
            flush=True,
        )

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[sft-v4] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
