"""Tiny local web UI + JSON API for Electron-25M (the from-scratch story model).

Zero extra dependencies (stdlib http.server + the repo's own torch code).

Run:
  .venv/bin/python -m electron.serve_tiny \
      --ckpt runs/electron-25m/final.pt \
      --tokenizer runs/electron-25m/tokenizer.json

Then open http://127.0.0.1:7860 in a browser.
POST /api/generate {"prompt": "Once upon a time,", "max_new_tokens": 200,
                    "temperature": 0.8, "top_k": 50, "top_p": 0.95, "seed": 0}
GET  /api/info
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from .chat_page import CHAT_PAGE
from .generate import load_model
from .tokenizer import BPETokenizer

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Electron-25M · from-scratch story model</title>
<style>
  :root {
    --bg:#0b1016; --panel:#121a24; --panel2:#0e151d; --line:#223041;
    --text:#e8eef6; --muted:#8ea2b8; --accent:#ffb454; --accent2:#7dd3fc;
    --ok:#86efac; --err:#fca5a5;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; background:
      radial-gradient(900px 500px at 85% -10%, rgba(255,180,84,.10), transparent 60%),
      radial-gradient(800px 500px at -10% 110%, rgba(125,211,252,.08), transparent 60%),
      var(--bg);
    color:var(--text); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif;
    min-height:100vh;
  }
  .wrap { max-width:880px; margin:0 auto; padding:32px 20px 60px; }
  header { display:flex; align-items:flex-start; justify-content:space-between; gap:16px; flex-wrap:wrap; }
  h1 { font-size:26px; margin:0 0 4px; letter-spacing:-.02em; }
  h1 span { color:var(--accent); }
  .sub { color:var(--muted); font-size:13.5px; margin:0; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
  .badge {
    font:12px/1 ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--muted);
    background:var(--panel); border:1px solid var(--line); border-radius:999px;
    padding:6px 10px; white-space:nowrap;
  }
  .badge b { color:var(--text); font-weight:600; }
  .card {
    margin-top:22px; background:linear-gradient(180deg,var(--panel),var(--panel2));
    border:1px solid var(--line); border-radius:16px; padding:18px;
    box-shadow:0 10px 30px rgba(0,0,0,.25);
  }
  label { display:block; font-size:12px; color:var(--muted); margin:0 0 6px; letter-spacing:.02em; }
  textarea {
    width:100%; min-height:92px; resize:vertical; background:#0a1017; color:var(--text);
    border:1px solid var(--line); border-radius:10px; padding:12px 14px; font:15px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;
    outline:none;
  }
  textarea:focus { border-color:var(--accent); box-shadow:0 0 0 3px rgba(255,180,84,.12); }
  .row { display:flex; gap:14px; flex-wrap:wrap; margin-top:14px; }
  .ctl { flex:1 1 130px; }
  .ctl .val { color:var(--text); font-weight:600; float:right; }
  input[type=range] { width:100%; accent-color:var(--accent); margin:8px 0 0; }
  input[type=number], input[type=text] {
    width:100%; background:#0a1017; color:var(--text); border:1px solid var(--line);
    border-radius:8px; padding:8px 10px; font:13px ui-monospace,SFMono-Regular,Menlo,monospace;
  }
  .actions { display:flex; gap:10px; margin-top:16px; align-items:center; flex-wrap:wrap; }
  button {
    background:var(--accent); color:#1a1204; border:0; border-radius:10px; padding:10px 18px;
    font:600 14px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; cursor:pointer;
    transition:transform .04s ease, filter .15s ease;
  }
  button:hover { filter:brightness(1.06); }
  button:active { transform:translateY(1px); }
  button.ghost { background:transparent; color:var(--muted); border:1px solid var(--line); font-weight:500; }
  button:disabled { opacity:.55; cursor:wait; }
  .hint { color:var(--muted); font-size:12px; }
  .outhead { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
  .outhead h2 { margin:0; font-size:13px; color:var(--muted); font-weight:500; letter-spacing:.04em; text-transform:uppercase; }
  .meta { font:12px ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--muted); }
  pre#out {
    margin:0; white-space:pre-wrap; word-break:break-word; min-height:120px;
    background:#0a1017; border:1px solid var(--line); border-radius:10px; padding:14px;
    font:14.5px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace; color:#e6f0fb;
  }
  pre#out .prompt { color:var(--muted); }
  pre#out .err { color:var(--err); }
  .samples { margin-top:10px; display:flex; gap:8px; flex-wrap:wrap; }
  .chip {
    background:var(--panel); color:var(--muted); border:1px solid var(--line);
    border-radius:999px; padding:6px 11px; font:12px ui-monospace,SFMono-Regular,Menlo,monospace;
    cursor:pointer;
  }
  .chip:hover { color:var(--text); border-color:#33485f; }
  .hdr-actions { display:flex; gap:8px; }
  .fab { display:none; }
  .modal[hidden] { display:none; }
  .modal {
    position:fixed; inset:0; background:rgba(4,8,12,.66); backdrop-filter:blur(2px);
    display:flex; align-items:center; justify-content:center; padding:16px; z-index:50;
  }
  .modal .card { margin:0; max-width:440px; width:100%; }
  .modal h2 { margin:0 0 12px; font-size:16px; }
  .keys { display:grid; grid-template-columns:auto 1fr; gap:9px 14px; font-size:13.5px; align-items:center; }
  kbd {
    font:12px ui-monospace,SFMono-Regular,Menlo,monospace; background:#0a1017;
    border:1px solid var(--line); border-bottom-width:2px; border-radius:6px; padding:3px 7px;
    color:var(--text); white-space:nowrap;
  }
  .keys span { color:var(--muted); }
  @media (max-width:640px) {
    .fab {
      display:flex; position:fixed; right:16px; width:48px; height:48px; border-radius:50%;
      align-items:center; justify-content:center; font-size:20px; padding:0; z-index:40;
      box-shadow:0 8px 24px rgba(0,0,0,.4);
    }
    #craftFab { bottom:20px; }
    #helpFab { bottom:80px; background:transparent; color:var(--muted); border:1px solid var(--line); }
    .hint { display:none; }
  }
  footer { margin-top:22px; color:var(--muted); font-size:12px; text-align:center; }
  a { color:var(--accent2); text-decoration:none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Electron<span>-25M</span></h1>
      <p class="sub">Tiny story model built from scratch — our own tokenizer, transformer &amp; training loop, random init → TinyStories.</p>
      <div class="badges" id="badges"></div>
    </div>
    <div class="hdr-actions">
      <button id="helpBtn" class="ghost" title="Keyboard shortcuts (?)">?</button>
    </div>
  </header>

  <section class="card">
    <label for="prompt">Prompt</label>
    <textarea id="prompt" spellcheck="false">Once upon a time,</textarea>
    <div class="samples" id="chips"></div>

    <div class="row">
      <div class="ctl">
        <label>New tokens <span class="val" id="toksV">200</span></label>
        <input id="toks" type="range" min="20" max="400" step="10" value="200">
      </div>
      <div class="ctl">
        <label>Temperature <span class="val" id="tempV">0.80</span></label>
        <input id="temp" type="range" min="0.10" max="1.50" step="0.05" value="0.80">
      </div>
      <div class="ctl">
        <label>Top-k <span class="val" id="topkV">50</span></label>
        <input id="topk" type="range" min="0" max="200" step="5" value="50">
      </div>
      <div class="ctl">
        <label>Top-p <span class="val" id="toppV">0.95</span></label>
        <input id="topp" type="range" min="0.50" max="1.00" step="0.01" value="0.95">
      </div>
      <div class="ctl" style="flex:0 1 110px">
        <label>Seed</label>
        <input id="seed" type="number" value="0" min="0" step="1">
      </div>
    </div>

    <div class="actions">
      <button id="go">Generate story</button>
      <button id="rand" class="ghost">Random seed</button>
      <span class="hint">⌘/Ctrl + Enter</span>
      <span id="status" class="hint"></span>
    </div>
  </section>

  <section class="card">
    <div class="outhead">
      <h2>Output</h2>
      <span class="meta" id="outmeta"></span>
    </div>
    <pre id="out"><span class="prompt">Waiting for a prompt…</span></pre>
  </section>

  <footer>All text is generated by a tiny from-scratch Electron model. Expect simple, imperfect language, not facts.</footer>
</div>

<div id="helpModal" class="modal" hidden>
  <div class="card">
    <h2>Keyboard shortcuts</h2>
    <div class="keys">
      <kbd>⌘ / Ctrl + Enter</kbd><span>Send prompt</span>
      <kbd>Q</kbd><span>Focus the prompt (craft)</span>
      <kbd>R</kbd><span>Random seed and send</span>
      <kbd>?</kbd><span>Open / close this help</span>
      <kbd>Esc</kbd><span>Close this help</span>
    </div>
    <div class="actions"><button id="helpClose">Got it</button></div>
  </div>
</div>
<button id="craftFab" class="fab" aria-label="Craft" title="Craft">✎</button>
<button id="helpFab" class="fab" aria-label="Help" title="Help">?</button>

<script>
const $ = id => document.getElementById(id);
const promptEl = $('prompt'), outEl = $('out'), goEl = $('go');
const samples = [
  "Once upon a time,",
  "Lily and Tim went to the park.",
  "The little dog was very sad because",
  "One day, a rabbit found a shiny red ball.",
  "Tom wanted to help his mom, so",
];
for (const s of samples) {
  const c = document.createElement('span');
  c.className = 'chip'; c.textContent = s;
  c.onclick = () => { promptEl.value = s; promptEl.focus(); };
  $('chips').appendChild(c);
}
const bind = (id, vid, fmt) => {
  const el = $(id), v = $(vid);
  const upd = () => v.textContent = fmt(el.value);
  el.addEventListener('input', upd); upd();
};
bind('toks', 'toksV', v => v);
bind('temp', 'tempV', v => Number(v).toFixed(2));
bind('topk', 'topkV', v => v);
bind('topp', 'toppV', v => Number(v).toFixed(2));

function esc(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

async function generate() {
  const body = {
    prompt: promptEl.value,
    max_new_tokens: Number($('toks').value),
    temperature: Number($('temp').value),
    top_k: Number($('topk').value) || 0,
    top_p: Number($('topp').value),
    seed: Number($('seed').value) || 0,
  };
  goEl.disabled = true; $('status').textContent = 'writing…';
  outEl.innerHTML = '<span class="prompt">' + esc(body.prompt) + '</span>';
  try {
    const r = await fetch('/api/generate', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    outEl.innerHTML = '<span class="prompt">' + esc(d.prompt) + '</span>' + esc(d.completion);
    if (d.chat) { promptEl.value = d.prompt + d.completion + '<|end|><|user|>'; }
    $('outmeta').textContent = d.new_tokens + ' tokens · ' + d.seconds.toFixed(2) + 's · ' + d.tok_per_s.toFixed(1) + ' tok/s';
    $('status').textContent = '';
  } catch (e) {
    outEl.innerHTML = '<span class="err">' + esc(String(e.message || e)) + '</span>';
    $('status').textContent = '';
  } finally { goEl.disabled = false; }
}
goEl.onclick = generate;
$('rand').onclick = () => { $('seed').value = Math.floor(Math.random()*100000); generate(); };
promptEl.addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') generate(); });

const helpModal = $('helpModal');
const toggleHelp = force => { helpModal.hidden = force === undefined ? !helpModal.hidden : !force; };
$('helpBtn').onclick = () => toggleHelp();
$('helpFab').onclick = () => toggleHelp();
$('helpClose').onclick = () => toggleHelp(false);
helpModal.addEventListener('click', e => { if (e.target === helpModal) toggleHelp(false); });
const craft = () => { promptEl.focus(); promptEl.scrollIntoView({behavior:'smooth', block:'center'}); };
$('craftFab').onclick = craft;
document.addEventListener('keydown', e => {
  const el = document.activeElement;
  if (e.key === 'Escape') { toggleHelp(false); return; }
  if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return;  // don't steal typing
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === '?') { e.preventDefault(); toggleHelp(); }
  else if (e.key === 'q' || e.key === 'Q') { e.preventDefault(); craft(); }
  else if (e.key === 'r' || e.key === 'R') { e.preventDefault(); $('rand').click(); }
});

(async () => {
  try {
    const info = await (await fetch('/api/info')).json();
    const b = $('badges');
    const items = [
      ['params', (info.params/1e6).toFixed(2) + 'M'],
      ['step', Number(info.step).toLocaleString()],
      ['tokens', (info.tokens_seen/1e6).toFixed(1) + 'M'],
      ['val loss', info.best_val != null ? Number(info.best_val).toFixed(4) : '—'],
      ['vocab', info.vocab],
      ['device', info.device],
    ];
    for (const [k, v] of items) {
      const s = document.createElement('span'); s.className = 'badge';
      s.innerHTML = k + ' <b>' + esc(String(v)) + '</b>'; b.appendChild(s);
    }
    outEl.innerHTML = '<span class="prompt">' + esc(promptEl.value) + '</span>';
  } catch (e) { $('status').textContent = 'could not load model info'; }
})();
</script>
</body>
</html>
"""


class State:
    model = None
    tok = None
    meta: dict = {}
    lock = threading.Lock()
    chat: bool = False
    page: str = ""


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ElectronTiny/1.0"

        def log_message(self, fmt, *args):  # quieter logs
            if "/api/generate" in (args[0] if args else ""):
                super().log_message(fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, state.page.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/info":
                self._json(200, state.meta)
            elif self.path == "/health":
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/generate":
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n > 0 else b"{}"
                req = json.loads(raw.decode("utf-8") or "{}")
            except Exception as e:
                self._json(400, {"error": f"bad JSON: {e}"})
                return

            prompt = str(req.get("prompt", "Once upon a time,"))
            if state.chat and "<|assistant|>" not in prompt:
                prompt = f"<|user|>{prompt}<|end|><|assistant|>"
            try:
                want = int(req.get("max_new_tokens", 200))
                temperature = float(req.get("temperature", 0.8))
                top_k = int(req.get("top_k", 50))
                top_p = float(req.get("top_p", 0.95))
                seed = int(req.get("seed", 0))
            except Exception as e:
                self._json(400, {"error": f"bad parameter: {e}"})
                return

            ctx = state.meta["max_seq_len"]
            prompt = prompt[:1000]
            ids_list = state.tok.encode(prompt)
            if not ids_list:
                ids_list = state.tok.encode("Once upon a time,")
                prompt = "Once upon a time,"
            # keep room for at least 1 generated token
            if len(ids_list) > ctx - 1:
                ids_list = ids_list[-(ctx - 1):]
                prompt = state.tok.decode(ids_list)
            want = max(1, min(want, ctx - len(ids_list)))
            temperature = max(0.01, min(2.0, temperature))
            top_k = max(0, min(1000, top_k)) or None

            with state.lock:
                try:
                    torch.manual_seed(seed)
                    ids = torch.tensor([ids_list], dtype=torch.long, device=state.device)
                    t0 = time.time()
                    out = state.model.generate(
                        ids, max_new_tokens=want, temperature=temperature,
                        top_k=top_k, top_p=max(0.01, min(1.0, top_p)),
                        stop_ids=({state.tok.special_ids["<|end|>"]} if state.chat else None),
                    )
                    secs = time.time() - t0
                    full = out[0].tolist()
                    new_ids = full[len(ids_list):]
                    completion = state.tok.decode(new_ids)
                    if state.chat and completion.endswith("<|end|>"):
                        completion = completion[: -len("<|end|>")]
                    shown_prompt = state.tok.decode(ids_list)
                except Exception as e:
                    self._json(500, {"error": f"{type(e).__name__}: {e}"})
                    return

            self._json(200, {
                "prompt": shown_prompt,
                "completion": completion,
                "chat": state.chat,
                "new_tokens": len(new_ids),
                "seconds": secs,
                "tok_per_s": len(new_ids) / secs if secs > 0 else 0.0,
                "seed": seed,
            })

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/electron-25m/final.pt")
    ap.add_argument("--tokenizer", default="runs/electron-25m/tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="cpu", help="cpu (default, plenty for 25M) or mps/cuda")
    ap.add_argument("--chat", action="store_true",
                    help="wrap prompts in <|user|>...<|end|><|assistant|> and stop at <|end|>")
    args = ap.parse_args()

    device = torch.device(args.device)
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        )

    tok = BPETokenizer.load(args.tokenizer)
    model, ckpt = load_model(args.ckpt, device)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    cfg = ckpt["config"]["model"]
    state = State()
    state.model, state.tok, state.device = model, tok, device
    state.chat = args.chat
    state.page = CHAT_PAGE if args.chat else PAGE
    state.meta = {
        "name": f"Electron-{params // 1_000_000}M",
        "params": params,
        "step": int(ckpt.get("step", 0)),
        "tokens_seen": int(ckpt.get("tokens_seen", 0)),
        "best_val": ckpt.get("best_val"),
        "vocab": cfg.get("vocab_size"),
        "max_seq_len": int(cfg.get("max_seq_len", 512)),
        "device": str(device),
        "chat": args.chat,
        "ckpt": args.ckpt,
    }
    print(f"[serve_tiny] loaded {params/1e6:.2f}M params, step {state.meta['step']:,}, "
          f"best_val {state.meta['best_val']}, device={device}")

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}"
    print(f"[serve_tiny] open {url}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve_tiny] bye")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
