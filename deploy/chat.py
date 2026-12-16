"""Local browser chat for LLM GGUF models (Electron-Coder / Qwen3-1.7B).

Zero extra deps beyond llama-cpp-python (already in .venv) + stdlib http.server.

Run:
  .venv/bin/python deploy/chat.py --model deploy/electron-coder-1.7b-Q4_K_M.gguf
  # open http://127.0.0.1:8080

Flags worth knowing:
  --no-think-prefill  pre-fill an empty Qwen3  block to skip thinking (for the
                      raw base model; Electron-Coder was fine-tuned without thinking).
  --system "..."      optional system message prepended to every conversation.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
STOP = [IM_END, IM_START]

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Electron · local chat</title>
<style>
  :root {
    --bg:#0b1016; --panel:#111923; --panel2:#0d141c; --line:#223041;
    --text:#e8eef6; --muted:#8ea2b8; --accent:#ffb454; --accent2:#7dd3fc;
    --user:#1b2a3d; --err:#fca5a5;
  }
  * { box-sizing:border-box; }
  html, body { height:100%; }
  body {
    margin:0; color:var(--text); background:
      radial-gradient(900px 500px at 85% -10%, rgba(255,180,84,.09), transparent 60%),
      radial-gradient(800px 500px at -10% 110%, rgba(125,211,252,.07), transparent 60%),
      var(--bg);
    font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif;
    display:flex; flex-direction:column;
  }
  .wrap { width:100%; max-width:860px; margin:0 auto; padding:18px 16px 0; flex:1; display:flex; flex-direction:column; min-height:0; }
  header { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:4px 2px 14px; flex-wrap:wrap; }
  h1 { font-size:20px; margin:0; letter-spacing:-.02em; }
  h1 span { color:var(--accent); }
  .sub { color:var(--muted); font-size:12.5px; margin:2px 0 0; }
  .badge { font:12px/1 ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--muted);
    background:var(--panel); border:1px solid var(--line); border-radius:999px; padding:6px 10px; }
  .badge b { color:var(--text); font-weight:600; }
  #chat {
    flex:1; min-height:0; overflow-y:auto; border:1px solid var(--line); border-radius:16px;
    background:linear-gradient(180deg,rgba(18,26,36,.85),rgba(13,20,28,.85)); padding:18px;
    display:flex; flex-direction:column; gap:14px;
  }
  .msg { max-width:86%; padding:10px 14px; border-radius:14px; white-space:pre-wrap; word-break:break-word; }
  .msg.user { align-self:flex-end; background:var(--user); border:1px solid #2a4160; border-bottom-right-radius:4px; }
  .msg.assistant { align-self:flex-start; background:#0a1017; border:1px solid var(--line); border-bottom-left-radius:4px; }
  .msg.error { align-self:flex-start; background:#2a1414; border:1px solid #5b2b2b; color:var(--err); }
  .msg .who { display:block; font-size:11px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); margin-bottom:4px; }
  .msg.assistant pre { margin:8px 0 0; padding:10px 12px; background:#060b11; border:1px solid var(--line); border-radius:8px; overflow-x:auto; font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace; }
  .msg.assistant code { font:13px ui-monospace,SFMono-Regular,Menlo,monospace; background:#0c141d; padding:1px 5px; border-radius:5px; }
  .cursor { display:inline-block; width:7px; height:15px; background:var(--accent); margin-left:2px; vertical-align:-2px; animation:blink 1s steps(2) infinite; }
  @keyframes blink { 50% { opacity:0; } }
  .empty { margin:auto; text-align:center; color:var(--muted); max-width:420px; }
  .empty b { color:var(--text); }
  .chips { display:flex; gap:8px; flex-wrap:wrap; justify-content:center; margin-top:12px; }
  .chip { background:var(--panel); color:var(--muted); border:1px solid var(--line); border-radius:999px; padding:7px 12px; font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace; cursor:pointer; }
  .chip:hover { color:var(--text); border-color:#33485f; }
  form { display:flex; gap:10px; padding:14px 0 18px; align-items:flex-end; }
  textarea {
    flex:1; min-height:48px; max-height:180px; resize:none; background:#0a1017; color:var(--text);
    border:1px solid var(--line); border-radius:12px; padding:11px 13px; font:15px/1.45 inherit; outline:none;
  }
  textarea:focus { border-color:var(--accent); box-shadow:0 0 0 3px rgba(255,180,84,.12); }
  button { background:var(--accent); color:#1a1204; border:0; border-radius:11px; padding:12px 18px; font:600 14px/1 inherit; cursor:pointer; }
  button:disabled { opacity:.55; cursor:wait; }
  button.ghost { background:transparent; color:var(--muted); border:1px solid var(--line); font-weight:500; padding:8px 12px; }
  .foot { display:flex; gap:10px; align-items:center; color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Electron <span>Chat</span></h1>
      <p class="sub">Runs locally on this Mac — nothing leaves your computer.</p>
    </div>
    <div style="display:flex;gap:8px;align-items:center">
      <span class="badge" id="modelBadge">loading…</span>
      <button class="ghost" id="clear">Clear</button>
    </div>
  </header>
  <div id="chat">
    <div class="empty" id="empty">
      <b>Start chatting.</b><br>
      Ask for code, explanations, or paste an error to debug.
      <div class="chips">
        <span class="chip">Write a Python function that checks if a number is prime.</span>
        <span class="chip">Explain Python decorators with a tiny example.</span>
        <span class="chip">Write a bash one-liner to find the 10 largest files here.</span>
      </div>
    </div>
  </div>
  <form id="form">
    <textarea id="input" rows="1" placeholder="Message Electron…  (Enter = send, Shift+Enter = newline)" autofocus></textarea>
    <button id="send" type="submit">Send</button>
  </form>
  <div class="foot"><span id="status"></span></div>
</div>
<script>
const $ = id => document.getElementById(id);
const chat = $('chat'), input = $('input'), send = $('send'), empty = $('empty');
let messages = [], busy = false;

function bubble(role, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.innerHTML = '<span class="who">' + (role === 'user' ? 'You' : 'Electron') + '</span>';
  const body = document.createElement('span'); body.className = 'body';
  d.appendChild(body);
  chat.appendChild(d); chat.scrollTop = chat.scrollHeight;
  return { d, body };
}
function renderText(el, text) {
  // tiny markdown-ish renderer: fenced code blocks + inline code
  const parts = text.split(/```/);
  el.innerHTML = '';
  parts.forEach((p, i) => {
    if (i % 2 === 1) {
      const lines = p.replace(/^[a-zA-Z0-9_+-]*\n/, '');
      const pre = document.createElement('pre'); pre.textContent = lines.replace(/\n$/, '');
      el.appendChild(pre);
    } else {
      const sp = document.createElement('span');
      sp.innerHTML = p.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
                       .replace(/`([^`]+)`/g, '<code>$1</code>');
      el.appendChild(sp);
    }
  });
}
async function ask(text) {
  if (busy || !text.trim()) return;
  busy = true; send.disabled = true; $('status').textContent = 'thinking…';
  if (empty) empty.remove();
  const user = bubble('user', ''); user.body.textContent = text;
  messages.push({ role:'user', content: text });
  input.value = ''; input.style.height = 'auto';

  const a = bubble('assistant', '');
  const cur = document.createElement('span'); cur.className = 'cursor'; a.body.appendChild(cur);
  let full = '';
  try {
    const res = await fetch('/api/chat', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ messages, temperature: 0.6, max_tokens: 1024 })
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ': ' + await res.text());
    const reader = res.body.getReader(); const dec = new TextDecoder();
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      full += dec.decode(value, { stream:true });
      renderText(a.body, full); a.body.appendChild(cur);
      chat.scrollTop = chat.scrollHeight;
    }
    cur.remove();
    if (!full.trim()) renderText(a.body, '(empty response)');
    messages.push({ role:'assistant', content: full });
    $('status').textContent = '';
  } catch (e) {
    cur.remove();
    a.d.className = 'msg error';
    a.body.textContent = String(e.message || e);
    $('status').textContent = '';
  } finally {
    busy = false; send.disabled = false; input.focus();
  }
}
$('form').addEventListener('submit', e => { e.preventDefault(); ask(input.value); });
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input.value); }
});
input.addEventListener('input', () => {
  input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 180) + 'px';
});
document.querySelectorAll('.chip').forEach(c => c.onclick = () => { input.value = c.textContent; ask(c.textContent); });
$('clear').onclick = () => { messages = []; chat.innerHTML = ''; location.reload(); };
(async () => {
  try {
    const info = await (await fetch('/api/info')).json();
    $('modelBadge').innerHTML = '<b>' + info.name + '</b> · ' + info.quant + ' · ' + info.n_ctx + ' ctx';
    document.title = info.name + ' · local chat';
  } catch (e) {}
})();
</script>
</body>
</html>
"""


class State:
    llm = None
    meta: dict = {}
    system: str | None = None
    no_think: bool = False
    lock = threading.Lock()


def render_prompt(messages: list[dict], system: str | None, no_think: bool, llm,
                  n_ctx: int, max_tokens: int) -> str:
    msgs = list(messages)
    if system:
        msgs = [{"role": "system", "content": system}] + msgs

    def render(ms):
        p = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in ms)
        p += f"{IM_START}assistant\n"
        if no_think:
            p += " thinking\n\n</think>\n\n"
        return p

    prompt = render(msgs)
    # Trim oldest turns until the prompt fits with room for the answer.
    budget = max(256, n_ctx - max_tokens - 32)
    try:
        def ntok(p):
            return len(llm.tokenize(p.encode("utf-8"), special=True))
        while len(msgs) > 1 and ntok(prompt) > budget:
            if msgs and msgs[0]["role"] == "system":
                msgs = msgs[1:]
            else:
                msgs = msgs[1:]
            prompt = render(msgs)
    except Exception:
        # fall back to a char budget if tokenize API differs
        while len(msgs) > 1 and len(prompt) > budget * 3:
            msgs = msgs[1:]
            prompt = render(msgs)
    return prompt


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, state.meta)
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                req = json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8") or "{}")
                messages = req.get("messages") or []
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                messages = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                            for m in messages if isinstance(m, dict)]
                temperature = float(req.get("temperature", 0.6))
                max_tokens = int(req.get("max_tokens", 1024))
            except Exception as e:
                self._json(400, {"error": f"bad request: {e}"})
                return

            n_ctx = state.meta["n_ctx"]
            max_tokens = max(16, min(max_tokens, n_ctx - 64))
            temperature = max(0.0, min(2.0, temperature))
            prompt = render_prompt(messages, state.system, state.no_think, state.llm, n_ctx, max_tokens)

            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

            def chunk(data: bytes) -> None:
                if not data:
                    return
                self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            try:
                with state.lock:
                    stream = state.llm.create_completion(
                        prompt, max_tokens=max_tokens, temperature=temperature,
                        top_p=0.95, top_k=40, repeat_penalty=1.05,
                        stop=STOP, stream=True,
                    )
                    for part in stream:
                        text = part["choices"][0].get("text", "")
                        chunk(text.encode("utf-8"))
            except BrokenPipeError:
                pass
            except Exception as e:
                try:
                    chunk(f"\n[error: {type(e).__name__}: {e}]".encode("utf-8"))
                except Exception:
                    pass
            finally:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except Exception:
                    pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deploy/electron-coder-1.7b-Q4_K_M.gguf")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--system", default=None)
    ap.add_argument("--no-think-prefill", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    from llama_cpp import Llama

    print(f"[chat] loading {args.model} …")
    llm = Llama(model_path=args.model, n_ctx=args.n_ctx, n_threads=args.threads,
                verbose=False, flash_attn=True)
    name = args.name or ("Electron-Coder-1.7B" if "electron-coder" in args.model.lower() else "Qwen3-1.7B base")
    quant = "Q4_K_M" if "q4_k_m" in args.model.lower() else "GGUF"
    state = State()
    state.llm = llm
    state.system = args.system
    state.no_think = args.no_think_prefill
    state.meta = {"name": name, "quant": quant, "n_ctx": args.n_ctx,
                  "model": args.model, "no_think_prefill": args.no_think_prefill}

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[chat] {name} ready — open http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[chat] bye")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
