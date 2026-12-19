"""Chat-style page for `electron.serve_tiny --chat`.

A ChatGPT-like transcript: user/assistant bubbles, a composer with a send
button, collapsible sampling settings and a keyboard-shortcut help popup.
The server keeps no history; the page rebuilds the full conversation text
with the tokenizer's turn markers on every request.
"""

CHAT_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Electron · chat</title>
<style>
  :root {
    --bg:#0b1016; --panel:#121a24; --panel2:#0e151d; --line:#223041;
    --text:#e8eef6; --muted:#8ea2b8; --accent:#ffb454; --accent2:#7dd3fc;
    --ok:#86efac; --err:#fca5a5;
  }
  * { box-sizing:border-box; }
  html, body { height:100%; }
  body {
    margin:0; background:
      radial-gradient(900px 500px at 85% -10%, rgba(255,180,84,.10), transparent 60%),
      radial-gradient(800px 500px at -10% 110%, rgba(125,211,252,.08), transparent 60%),
      var(--bg);
    color:var(--text); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif;
    display:flex; justify-content:center;
  }
  .app { width:100%; max-width:880px; height:100dvh; display:flex; flex-direction:column; padding:16px 16px 0; }
  header { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; }
  h1 { font-size:22px; margin:0; letter-spacing:-.02em; }
  h1 span { color:var(--accent); }
  .sub { color:var(--muted); font-size:12.5px; margin:2px 0 0; }
  .badges { display:flex; gap:6px; flex-wrap:wrap; margin-top:8px; }
  .badge {
    font:11.5px/1 ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--muted);
    background:var(--panel); border:1px solid var(--line); border-radius:999px; padding:5px 9px;
  }
  .badge b { color:var(--text); font-weight:600; }
  .chat { flex:1; overflow-y:auto; display:flex; flex-direction:column; gap:12px; padding:18px 2px; }
  .msg { max-width:84%; padding:10px 14px; border-radius:16px; white-space:pre-wrap; word-break:break-word; font-size:14.5px; }
  .msg.user { align-self:flex-end; background:var(--accent); color:#1a1204; border-bottom-right-radius:5px; }
  .msg.bot {
    align-self:flex-start; background:linear-gradient(180deg,var(--panel),var(--panel2));
    border:1px solid var(--line); border-bottom-left-radius:5px;
  }
  .msg.err { align-self:flex-start; border:1px solid #5b2a2a; color:var(--err); }
  .msg .meta { display:block; margin-top:6px; font:11px ui-monospace,SFMono-Regular,Menlo,monospace; color:var(--muted); }
  .empty { color:var(--muted); text-align:center; margin:auto 0; font-size:13.5px; }
  .chips { display:flex; gap:8px; flex-wrap:wrap; justify-content:center; margin-top:14px; }
  .chip {
    background:var(--panel); color:var(--muted); border:1px solid var(--line); border-radius:999px;
    padding:6px 11px; font:12px ui-monospace,SFMono-Regular,Menlo,monospace; cursor:pointer;
  }
  .chip:hover { color:var(--text); border-color:#33485f; }
  #status { color:var(--muted); font-size:12px; min-height:16px; padding-bottom:4px; text-align:center; }
  details.settings { border-top:1px solid var(--line); padding-top:8px; }
  details.settings summary { cursor:pointer; color:var(--muted); font-size:12.5px; }
  .row { display:flex; gap:14px; flex-wrap:wrap; margin-top:10px; }
  .ctl { flex:1 1 120px; }
  .ctl label { display:block; font-size:11.5px; color:var(--muted); }
  .ctl .val { float:right; color:var(--text); font-weight:600; }
  input[type=range] { width:100%; accent-color:var(--accent); margin-top:6px; }
  input[type=number] {
    width:100%; background:#0a1017; color:var(--text); border:1px solid var(--line);
    border-radius:8px; padding:6px 8px; font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;
  }
  .composer { display:flex; gap:10px; align-items:flex-end; padding:10px 0 14px; }
  textarea#prompt {
    flex:1; resize:none; max-height:180px; min-height:46px; background:#0a1017; color:var(--text);
    border:1px solid var(--line); border-radius:12px; padding:12px 14px; font:14.5px/1.45 inherit;
    outline:none;
  }
  textarea#prompt:focus { border-color:var(--accent); box-shadow:0 0 0 3px rgba(255,180,84,.12); }
  button {
    background:var(--accent); color:#1a1204; border:0; border-radius:12px; padding:12px 16px;
    font:600 14px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; cursor:pointer;
  }
  button:hover { filter:brightness(1.06); }
  button:disabled { opacity:.55; cursor:wait; }
  button.ghost { background:transparent; color:var(--muted); border:1px solid var(--line); font-weight:500; padding:8px 12px; }
  .modal[hidden] { display:none; }
  .modal {
    position:fixed; inset:0; background:rgba(4,8,12,.66); backdrop-filter:blur(2px);
    display:flex; align-items:center; justify-content:center; padding:16px; z-index:50;
  }
  .modal .card {
    max-width:440px; width:100%; background:linear-gradient(180deg,var(--panel),var(--panel2));
    border:1px solid var(--line); border-radius:16px; padding:18px;
  }
  .modal h2 { margin:0 0 12px; font-size:16px; }
  .keys { display:grid; grid-template-columns:auto 1fr; gap:9px 14px; font-size:13.5px; align-items:center; }
  kbd {
    font:12px ui-monospace,SFMono-Regular,Menlo,monospace; background:#0a1017;
    border:1px solid var(--line); border-bottom-width:2px; border-radius:6px; padding:3px 7px;
    color:var(--text); white-space:nowrap;
  }
  .keys span { color:var(--muted); }
  @media (max-width:640px) {
    .app { padding:12px 10px 0; }
    #go { width:46px; height:46px; padding:0; border-radius:50%; font-size:17px; }
    #go .label { display:none; }
    .msg { max-width:92%; }
  }
  @media (min-width:641px) { #go .icon { display:none; } }
</style>
</head>
<body>
<div class="app">
  <header>
    <div>
      <h1>Electron<span>-100M</span></h1>
      <p class="sub">From-scratch tiny language model · chat mode</p>
      <div class="badges" id="badges"></div>
    </div>
    <div><button id="helpBtn" class="ghost" title="Keyboard shortcuts (?)">?</button></div>
  </header>

  <main id="chat" class="chat">
    <div class="empty" id="empty">
      Start the conversation…
      <div class="chips" id="chips"></div>
    </div>
  </main>

  <div id="status"></div>

  <details class="settings">
    <summary>Settings</summary>
    <div class="row">
      <div class="ctl"><label>New tokens <span class="val" id="toksV">120</span></label>
        <input id="toks" type="range" min="20" max="400" step="10" value="120"></div>
      <div class="ctl"><label>Temperature <span class="val" id="tempV">0.80</span></label>
        <input id="temp" type="range" min="0.10" max="1.50" step="0.05" value="0.80"></div>
      <div class="ctl"><label>Top-k <span class="val" id="topkV">50</span></label>
        <input id="topk" type="range" min="0" max="200" step="5" value="50"></div>
      <div class="ctl"><label>Top-p <span class="val" id="toppV">0.95</span></label>
        <input id="topp" type="range" min="0.50" max="1.00" step="0.01" value="0.95"></div>
      <div class="ctl" style="flex:0 1 100px"><label>Seed</label>
        <input id="seed" type="number" value="0" min="0" step="1"></div>
    </div>
  </details>

  <div class="composer">
    <textarea id="prompt" rows="1" placeholder="Message Electron…"></textarea>
    <button id="go" title="Send (⌘/Ctrl+Enter)"><span class="icon">➤</span><span class="label">Send</span></button>
  </div>
</div>

<div id="helpModal" class="modal" hidden>
  <div class="card">
    <h2>Keyboard shortcuts</h2>
    <div class="keys">
      <kbd>⌘ / Ctrl + Enter</kbd><span>Send message</span>
      <kbd>Q</kbd><span>Focus the composer</span>
      <kbd>Enter</kbd><span>New line</span>
      <kbd>?</kbd><span>Open / close this help</span>
      <kbd>Esc</kbd><span>Close this help</span>
    </div>
    <div style="margin-top:14px;text-align:right"><button id="helpClose">Got it</button></div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const promptEl = $('prompt'), chatEl = $('chat'), goEl = $('go'), statusEl = $('status');
let convo = '';

const starters = ['What is a variable in Python?', 'Write a haiku about the sea.', 'Explain loops like I am five.'];
for (const s of starters) {
  const c = document.createElement('span');
  c.className = 'chip'; c.textContent = s;
  c.onclick = () => { promptEl.value = s; promptEl.focus(); };
  $('chips').appendChild(c);
}

function addMsg(role, text, meta) {
  const empty = $('empty'); if (empty) empty.remove();
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text;
  if (meta) {
    const m = document.createElement('span');
    m.className = 'meta'; m.textContent = meta; d.appendChild(m);
  }
  chatEl.appendChild(d);
  chatEl.scrollTop = chatEl.scrollHeight;
  return d;
}

function autoGrow() {
  promptEl.style.height = 'auto';
  promptEl.style.height = Math.min(promptEl.scrollHeight, 180) + 'px';
}
promptEl.addEventListener('input', autoGrow);

const bind = (id, vid, fmt) => {
  const el = $(id), v = $(vid);
  const upd = () => v.textContent = fmt(el.value);
  el.addEventListener('input', upd); upd();
};
bind('toks', 'toksV', v => v);
bind('temp', 'tempV', v => Number(v).toFixed(2));
bind('topk', 'topkV', v => v);
bind('topp', 'toppV', v => Number(v).toFixed(2));

async function send() {
  const text = promptEl.value.trim();
  if (!text || goEl.disabled) return;
  addMsg('user', text);
  promptEl.value = ''; autoGrow();
  convo += '<|user|>' + text + '<|end|><|assistant|>';
  const body = {
    prompt: convo,
    max_new_tokens: Number($('toks').value),
    temperature: Number($('temp').value),
    top_k: Number($('topk').value) || 0,
    top_p: Number($('topp').value),
    seed: Number($('seed').value) || 0,
  };
  goEl.disabled = true; statusEl.textContent = 'Electron is thinking…';
  try {
    const r = await fetch('/api/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
    const reply = (d.completion || '').trim();
    addMsg('bot', reply || '(empty reply)',
           d.new_tokens + ' tokens · ' + d.seconds.toFixed(2) + 's · ' + d.tok_per_s.toFixed(1) + ' tok/s');
    convo += reply + '<|end|>';
  } catch (e) {
    addMsg('err', String(e.message || e));
  } finally {
    goEl.disabled = false; statusEl.textContent = ''; promptEl.focus();
  }
}
goEl.onclick = send;
promptEl.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); send(); }
});

const helpModal = $('helpModal');
const toggleHelp = force => { helpModal.hidden = force === undefined ? !helpModal.hidden : !force; };
$('helpBtn').onclick = () => toggleHelp();
$('helpClose').onclick = () => toggleHelp(false);
helpModal.addEventListener('click', e => { if (e.target === helpModal) toggleHelp(false); });
document.addEventListener('keydown', e => {
  const el = document.activeElement;
  if (e.key === 'Escape') { toggleHelp(false); return; }
  if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return;  // don't steal typing
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === '?') { e.preventDefault(); toggleHelp(); }
  else if (e.key === 'q' || e.key === 'Q') { e.preventDefault(); promptEl.focus(); }
});

(async () => {
  try {
    const info = await (await fetch('/api/info')).json();
    const b = $('badges');
    const items = [
      ['params', (info.params / 1e6).toFixed(2) + 'M'],
      ['step', Number(info.step).toLocaleString()],
      ['tokens', (info.tokens_seen / 1e6).toFixed(1) + 'M'],
      ['val', info.best_val != null ? Number(info.best_val).toFixed(4) : '—'],
      ['device', info.device],
    ];
    for (const [k, v] of items) {
      const s = document.createElement('span'); s.className = 'badge';
      s.textContent = k + ' ';
      const bold = document.createElement('b'); bold.textContent = String(v);
      s.appendChild(bold); b.appendChild(s);
    }
  } catch (e) {}
})();
</script>
</body>
</html>
"""
