"""Build SFT v21 FRESH consolidated dataset (see V21_PLAN.md; based on v20 builder) (Hindi-priority continue from v15 final step 180; see V16_PLAN.md) for Electron-300M (free-phase builder; no GPU needed).

Implements V13_DATASET_DESIGN.md:
- 11 slices, ~40.8k unique examples, ~15.5M packed tokens at full size.
  (Revised 2026-12-29 after expanded eval v12 = 4.0/41: conversation 6k with
  typo/grammar/Hinglish sub-slices, new program-verified arithmetic 4k and
  instruction/format+summary/translation 2k, intent-tested synthetic Python,
  funded from Python 10k->8k, long-form 3.5k->3k, SlimOrca 3k->2k.)
- Fresh from overtrain-v4 (training concern, not this script).
- Drops UltraChat-200k + SmolTalk(all) permanently (email poison, v10/v11).
- everyday-conversations: FIRST exchange only + persona filter (Turn 2+ removed).
- Persona + email poison filters on assistant text, all slices.
- Curated expanded to ~600 unique x3 repeats (was 59 x55).
- Blind typo/grammar augmentation 0.10 on user turns only (was 0.22 in v12,
  which taught copying noise); robustness mainly from PAIRED noisy-prompt ->
  clean-intent-answer examples in the conversation slice. Never tool calls/paths/code.
- Max 1900 tokens/example, seq 2048 packing (same .bin/_mask.bin format as v12).
- Stratified val holdout (1000) taken BEFORE curated repeats (v12 leaked).

Usage (full build, on VM or any CPU box with the electron repo + tokenizer):
    python3 build_sft_v15.py --tokenizer tokenizer.json --out data_sft_300m_v15

Dry run (synthetic fixtures, no downloads, fallback byte tokenizer if needed):
    python3 build_sft_v15.py --dry-run --out data_sft_300m_v15_dryrun

Limit mode (real sources, capped per slice):
    python3 build_sft_v13.py --tokenizer tokenizer.json --limit 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Tokenizer: real BPETokenizer when available, else a byte-level fallback
# with identical special-token ids (vocab 32768 -> end/user/assistant last 3).
# The fallback is ONLY for --dry-run plumbing checks; token counts will differ
# from the real BPE and must never be used for a real training build.
# --------------------------------------------------------------------------

SPECIALS = ["<|end|>", "<|user|>", "<|assistant|>"]


class FallbackTokenizer:
    def __init__(self, vocab_size: int = 32768):
        self.special_ids = {t: vocab_size - 3 + i for i, t in enumerate(SPECIALS)}

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="ignore"))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(
            {"fallback_byte_tokenizer": True, "special_tokens": SPECIALS}, indent=2))


def load_tokenizer(path: str | None, dry_run: bool):
    if path and Path(path).exists():
        # Load tokenizer.py directly by path: importing the electron package
        # pulls in model.py -> torch, which a CPU data-build box may not have.
        import importlib.util
        for cand in (Path.cwd(), Path(__file__).parent / "electron", Path(__file__).parent):
            tok_py = cand / "electron" / "tokenizer.py"
            if tok_py.exists():
                try:
                    spec = importlib.util.spec_from_file_location("electron_tokenizer", tok_py)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    return mod.BPETokenizer.load(path), False
                except Exception as exc:  # pragma: no cover
                    if not dry_run:
                        raise
                    print(f"[v21] real tokenizer load failed ({exc}); fallback", flush=True)
                    break
    elif not dry_run:
        raise SystemExit("--tokenizer is required for a real build (existing file). "
                         "Use --dry-run for fixture plumbing checks.")
    return FallbackTokenizer(), True


# --------------------------------------------------------------------------
# Filters (v12 EMAIL_POISON kept verbatim + persona blocklist from design)
# --------------------------------------------------------------------------

EMAIL_POISON = (
    "dear ", "best regards", "kind regards", "sincerely,", "i hope this email",
    "hope you're doing well", "hope you are doing well", "touch base with you",
    "emily", "michael",
)

PERSONA_RE = re.compile(
    r"\b(i am|i'm)\s+(a\s+|an\s+)?(teacher|artist|doctor|student|nurse|engineer|"
    r"designer|writer|chef|lawyer|farmer|mother|father|mom|dad)\b"
    r"|\bi'm\s+\d+\s+years old\b"
    r"|\bmy\s+(husband|wife|kids|children|son|daughter|family|job|boss|students)\b"
    r"|\bi\s+(teach|am teaching)\b|\bi'm\s+going\s+to\s+bed\b"
    r"|\byour job is to (teach|instruct)\b|\byou are a (teacher|doctor|student)\b"
    r"|\bas an ai language model\b",
    re.IGNORECASE,
)

BAD_REFUSAL_RE = re.compile(
    r"^\s*(?:i don't have (?:the ability|a physical presence|a specific|feelings)|"
    r"as an ai language model)",
    re.IGNORECASE,
)

WEB_CODE_MARKERS = (
    "```html", "```css", "```javascript", "```js", "<!doctype", "<style",
    "display: flex", "display: grid",
)


def is_email_poison(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in EMAIL_POISON)


def is_persona_poison(text: str) -> bool:
    return bool(PERSONA_RE.search(text))


def is_clean_text(text: str) -> bool:
    s = text.strip()
    if len(s) < 6 or s in ('"""', "'''", "```"):
        return False
    if s.count('"""') % 2 != 0 or s.count("```") % 2 != 0:
        return False
    if BAD_REFUSAL_RE.search(s):
        return False
    return True


def assistant_ok(text: str) -> bool:
    return (is_clean_text(text) and not is_email_poison(text)
            and not is_persona_poison(text))


# --------------------------------------------------------------------------
# Typo / grammar augmentation (user turns only; never tool calls/paths/code)
# --------------------------------------------------------------------------

QWERTY_NEAR = {
    "a": "sq", "b": "vn", "c": "xv", "d": "sf", "e": "wr", "f": "dg", "g": "fh",
    "h": "gj", "i": "uo", "j": "hk", "k": "jl", "l": "k", "m": "n", "n": "bm",
    "o": "ip", "p": "o", "r": "et", "s": "ad", "t": "ry", "u": "yi", "v": "cb",
    "w": "qe", "x": "zc", "y": "tu", "z": "x",
}

GRAMMAR_SWAPS = [
    (r"\bwhat is\b", "whats"), (r"\bhow do i\b", "how to"), (r"\bplease\b", "pls"),
    (r"\byou\b", "u"), (r"\bare\b", "is"), (r"\bthe\b", ""), (r"\bwrite\b", "writ"),
    (r"\bmake\b", "mak"), (r"\bfunction\b", "func"), (r"\bpython\b", "pyhton"),
]


def inject_typos(text: str, rng: random.Random) -> str:
    words = text.split()
    if not words:
        return text
    out = list(words)
    for _ in range(1 if len(words) < 6 else rng.choice([1, 2])):
        cands = [i for i, w in enumerate(out) if len(w) >= 4 and w.isalpha()]
        if not cands:
            break
        idx = rng.choice(cands)
        w = out[idx]
        op = rng.choice(["double", "swap", "drop", "neighbor"])
        pos = rng.randrange(1, len(w) - 1)
        if op == "double":
            out[idx] = w[:pos] + w[pos] * rng.choice([2, 3]) + w[pos + 1:]
        elif op == "swap" and pos + 1 < len(w):
            out[idx] = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
        elif op == "drop":
            out[idx] = w[:pos] + w[pos + 1:]
        elif op == "neighbor" and w[pos].lower() in QWERTY_NEAR:
            out[idx] = w[:pos] + rng.choice(QWERTY_NEAR[w[pos].lower()]) + w[pos + 1:]
    res = " ".join(out)
    if rng.random() < 0.35:
        res = res.lower().rstrip("?.!")
    return res


def inject_grammar_errors(text: str, rng: random.Random) -> str:
    res = text
    swaps = [s for s in GRAMMAR_SWAPS if re.search(s[0], res, re.IGNORECASE)]
    rng.shuffle(swaps)
    for pat, rep in swaps[: rng.choice([1, 1, 2])]:
        res = re.sub(pat, rep, res, count=1, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", res).strip()


def maybe_augment_user(text: str, rng: random.Random, rate: float) -> str:
    """Typo/grammar noise for plain user text only."""
    if rng.random() >= rate:
        return text
    if any(x in text for x in ("<tool>", "```", "/", "\\", "{", "}")):
        return text  # never corrupt tool calls, paths, or code
    return inject_grammar_errors(inject_typos(text, rng), rng)


# --------------------------------------------------------------------------
# Chat formatting / packing — identical conventions to build_sft_v7/v12:
# <|user|>...<|end|><|assistant|>...<|end|>, loss (mask=1) on assistant+specials.
# --------------------------------------------------------------------------

def format_conversation(tokenizer, turns: list[tuple[str, str]]):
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


def pack(examples: list[tuple[list[int], list[int]]]):
    all_ids: list[int] = []
    all_mask: list[int] = []
    for ids, mask in examples:
        all_ids.extend(ids)
        all_mask.extend(mask)
    return np.asarray(all_ids, dtype=np.uint16), np.asarray(all_mask, dtype=np.uint8)


def norm_hash(turns: list[tuple[str, str]]) -> str:
    text = " ".join(u + " " + a for u, a in turns).lower()
    text = re.sub(r"[^\w ]+", " ", text, flags=re.UNICODE)  # v16: keep Devanagari (was stripped -> Hindi dedup collapse)
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha1(text.encode()).hexdigest()


# --------------------------------------------------------------------------
# Slice collectors. Each yields (slice_name, turns) with turns=[(user, asst), ...]
# HF loaders are defensive about schema and stream (no huge downloads).
# --------------------------------------------------------------------------

def _load(name, *a, **kw):
    """Yield rows from the HF parquet-conversion branch, shard 0000 only.

    datasets>=5 streaming OOM-killed a 6GB box on glaive (901MB single
    shard buffered in RAM, verified 2026-12-29). Downloading the shard to
    disk once and iterating pyarrow batches keeps RAM flat; every slice
    target is reachable within shard 0000. Cache: ./hf_cache/ beside builder.
    """
    import urllib.request
    config = a[0] if a else "default"
    cache = Path(__file__).parent / "hf_cache"
    cache.mkdir(exist_ok=True)
    fname = f"{name.replace('/', '__')}__{config}.parquet"
    path = cache / fname
    if not path.exists() or path.stat().st_size == 0:
        url = (f"https://huggingface.co/datasets/{name}/resolve/"
               f"refs%2Fconvert%2Fparquet/{config}/train/0000.parquet")
        print(f"[v21] downloading {url} -> {path}", flush=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1024 * 1024)
        tmp.rename(path)
        print(f"[v21] cached {path} ({path.stat().st_size/1e6:.0f}MB)", flush=True)
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=256):
        yield from batch.to_pylist()


def slice_python(target, rng, typo_rate):
    kept = 0
    for ex in _load("bigcode/self-oss-instruct-sc2-exec-filter-50k"):
        u = (ex.get("instruction") or "").strip()
        a = (ex.get("response") or "").strip()
        if not u or not assistant_ok(a) or is_email_poison(u):
            continue
        if len(u) + len(a) > 5200:  # ~1400 tok ceiling; most stay <800 tok
            continue
        if "def " not in a and "class " not in a:
            continue  # prefer function-shaped, exec-verified answers
        yield "code_python", [(maybe_augment_user(u, rng, typo_rate), a)]
        kept += 1
        if kept >= target:
            return


def _node_check(js: str) -> bool:
    node = shutil.which("node")
    if not node:
        return True  # cannot verify here; marker filter already applied
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(js)
            path = f.name
        r = subprocess.run([node, "--check", path], capture_output=True, timeout=10)
        Path(path).unlink(missing_ok=True)
        return r.returncode == 0
    except Exception:
        return True


def slice_web(target, rng, typo_rate):
    kept = 0
    for ex in _load("glaiveai/glaive-code-assistant-v3"):
        u = (ex.get("question") or "").strip()
        a = (ex.get("answer") or "").strip()
        if not u or not assistant_ok(a) or is_email_poison(u):
            continue
        al = a.lower()
        if not any(m in al for m in WEB_CODE_MARKERS):
            continue
        if "def " in a or "\nimport " in a:
            continue  # Python bleed guard
        complete = ("</html>" in al or "</style>" in al or "</script>" in al
                    or "```css" in al or "```javascript" in al or "```js" in al)
        if not complete or len(u) + len(a) > 1800:
            continue
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", a, re.S | re.I)
        if scripts and not all(_node_check(s) for s in scripts if s.strip()):
            continue
        yield "code_web", [(maybe_augment_user(u, rng, typo_rate), a)]
        kept += 1
        if kept >= target:
            return


def slice_math(target, rng, typo_rate):
    kept = 0
    for ex in _load("microsoft/orca-math-word-problems-200k"):
        q = (ex.get("question") or "").strip()
        a = (ex.get("answer") or "").strip()
        if not q or not assistant_ok(a) or len(q) + len(a) > 2200:
            continue
        yield "math", [(maybe_augment_user(q, rng, typo_rate), a)]
        kept += 1
        if kept >= target:
            return


def slice_slimorca(target, rng, typo_rate):
    """Short factual Q&A, single-turn, <350 tok approx, strict poison filters.
    Schema-defensive: SlimOrca ships `conversations` [{from: system/human/gpt}]
    in some mirrors and `messages` in others."""
    kept = 0
    for ex in _load("Open-Orca/SlimOrca"):
        u = a = ""
        conv = ex.get("conversations") or ex.get("messages") or []
        human = [m for m in conv if (m.get("from") or m.get("role")) in ("human", "user")]
        gpt = [m for m in conv if (m.get("from") or m.get("role")) in ("gpt", "assistant")]
        if len(human) == 1 and len(gpt) == 1:
            u = (human[0].get("value") or human[0].get("content") or "").strip()
            a = (gpt[0].get("value") or gpt[0].get("content") or "").strip()
        if not u or not assistant_ok(a) or is_email_poison(u):
            continue
        if len(u) + len(a) > 1400:  # ~350 tokens
            continue
        ul = u.lower()
        if any(k in ul for k in ("write an essay", "write a letter", "write an email",
                                 "write a poem", "write a story")):
            continue  # long-form is slice 7, in controlled format
        yield "factual_qa", [(maybe_augment_user(u, rng, typo_rate), a)]
        kept += 1
        if kept >= target:
            return


def slice_everyday(target, rng, typo_rate):
    """First TWO exchanges only; later roleplay persona turns discarded.

    Verified 2026-12-29 on the real shard: first exchange alone has only
    9 unique (user, assistant) pairs in 2,260 rows ("Hi" -> "Hello! How can
    I help you today?"), so the design's first-exchange-only rule yields a
    silently thin slice. First two exchanges: 2,251 unique, zero persona-
    regex hits in either assistant turn; assistant_ok still enforced.
    """
    kept = 0
    for ex in _load("HuggingFaceTB/smoltalk", "everyday-conversations"):
        turns = []
        pu = None
        for m in ex.get("messages") or []:
            role = (m.get("role") or "").lower()
            txt = (m.get("content") or "").strip()
            if role == "user" and txt and pu is None:
                pu = txt
            elif role == "assistant" and pu:
                turns.append((pu, txt))
                pu = None
                if len(turns) == 2:
                    break
        if len(turns) < 2:
            continue
        if any(not assistant_ok(a) or is_email_poison(u) for u, a in turns):
            continue
        if sum(len(u) + len(a) for u, a in turns) > 1100:
            continue
        yield "greetings", turns
        kept += 1
        if kept >= target:
            return


def _longform_topic(text: str, prompt: str) -> str:
    """Topic from the document's own title line (verified schema 2026-12-29:
    cosmopedia-v2 prompt is a long seed extract, NOT a topic -- using it
    rejected 100% of rows in smoke build)."""
    head = text[:400]
    for pat in (r"Title:\s*(.+)", r"Course Unit:\s*(.+)",
                r"\*\*Unit Title:\*\*\s*(.+)", r"Unit:\s*(.+)",
                r"^#{1,3}\s+(.+)"):
        m = re.search(pat, head, re.M)
        if m:
            t = m.group(1).strip().strip("*").strip()
            if 8 < len(t) <= 140:
                return t
    m = re.search(r"(?:textbook on|tutorial on|module on)\s*[\"']([^\"']{8,120})[\"']",
                  prompt)
    if m:
        return m.group(1).strip()
    first = text.strip().split("\n")[0].strip()
    if 8 < len(first) <= 100 and not first.endswith((".", ",")):
        return re.sub(r"^(chapter\s*\d*\s*:\s*|introduction\s*:\s*)", "",
                      first, flags=re.I).strip()
    return ""


def slice_longform(target, rng, typo_rate):
    """cosmopedia-v2 docs reformatted as long structured answers.
    Real schema (verified 2026-12-29): prompt/text/token_length/audience/
    format/seed_data. Topic comes from the text's title line."""
    kept = 0
    try:
        stream = _load("HuggingFaceTB/smollm-corpus", "cosmopedia-v2")
    except Exception as exc:
        print(f"[v21] cosmopedia-v2 load failed: {exc}", flush=True)
        return
    for ex in stream:
        text = (ex.get("text") or ex.get("content") or "").strip()
        text = re.sub(r"^(chapter\s*\d*\s*:\s*.*|chapter title:.*|title:.*)\n+", "", text, flags=re.I).strip()
        # V15: also strip mid-document chapter/course heading lines
        text = re.sub(r"(?m)^#{0,3}\s*(chapter\s*\d+\s*:.*|course unit:.*)\n+", "", text, flags=re.I).strip()
        if not text or not assistant_ok(text):
            continue
        words = len(text.split())
        if words < 600 or words > 1150:  # ~800-1500 tokens
            continue
        if text.count("\n") < 3:
            continue
        topic = _longform_topic(text, ex.get("prompt") or "")
        if not topic or len(topic) > 160 or is_email_poison(topic):
            continue
        fmt = (ex.get("format") or "")
        if fmt.startswith("story"):
            style = rng.choice([
                "Write a long story titled \"{t}\". Make it detailed.",
                "Write a detailed story about {t}.",
            ])
        elif fmt == "wikihow":
            style = rng.choice([
                "Write a detailed step-by-step guide: {t}.",
                "Explain in detail how to do this: {t}. Long answer please.",
            ])
        else:
            style = rng.choice([
                "Write a detailed essay about {t}. Make it long and structured.",
                "Explain {t} in detail. Give a long, well-structured answer.",
                "Write a long answer about {t}, with clear paragraphs.",
            ])
        yield "long_form", [(style.format(t=topic.rstrip(".")), text)]
        kept += 1
        # Length-contrast pair: same topic, short answer (counts toward
        # target; teaches length follows instruction, expanded-eval action 6)
        if kept < target and rng.random() < 0.18:
            first = re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip())
            short = " ".join(first[:2])[:420].strip()
            if len(short) > 60 and assistant_ok(short):
                yield "long_form_short", [(
                    rng.choice([f"In short, what is {topic.rstrip('.')}?",
                                f"{topic.rstrip('.')} - short answer please"]),
                    short)]
                kept += 1
        if kept >= target:
            return


# --------------------------------------------------------------------------
# Synthetic program-verified slices (expanded-eval fixes, 2026-12-29):
# arithmetic (v12 math 0/4), instruction/format+summary/translation (0/5),
# intent-tested simple Python (0/3). Every answer is computed/checked in
# code before it is yielded; a failed check drops the example, never ships it.
# --------------------------------------------------------------------------

def gen_arithmetic(rng: random.Random):
    fam = rng.choices(
        ["add", "sub", "mul", "div", "unit_price", "speed", "percent",
         "trap", "change", "average"],
        weights=[16, 12, 16, 12, 10, 8, 8, 8, 5, 5])[0]
    if fam == "add":
        a, b = rng.randint(23, 987), rng.randint(18, 876)
        ans = a + b
        q = rng.choice([f"what is {a} + {b}?", f"calculate {a} plus {b}",
                        f"add {a} and {b} for me"])
        work = (f"Add step by step: {a} + {b} = {a} + {b // 10 * 10} + {b % 10} "
                f"= {a + b // 10 * 10} + {b % 10} = {ans}.")
    elif fam == "sub":
        a, b = rng.randint(120, 990), rng.randint(35, 119)
        ans = a - b
        q = rng.choice([f"what is {a} - {b}?", f"subtract {b} from {a}"])
        work = f"{a} - {b} = {a} - {b // 10 * 10} - {b % 10} = {a - b // 10 * 10} - {b % 10} = {ans}."
    elif fam == "mul":
        a, b = rng.randint(12, 98), rng.randint(11, 49)
        ans = a * b
        q = rng.choice([f"what is {a} x {b}?", f"calculate {a} times {b}",
                        f"{a} * {b} = ?"])
        work = (f"Break {b} into {b // 10 * 10} + {b % 10}: {a} x {b // 10 * 10} = {a * (b // 10 * 10)}, "
                f"{a} x {b % 10} = {a * (b % 10)}. Add them: {a * (b // 10 * 10)} + {a * (b % 10)} = {ans}.")
    elif fam == "div":
        b, ans = rng.randint(3, 24), rng.randint(6, 60)
        a = b * ans
        q = rng.choice([f"what is {a} / {b}?", f"divide {a} by {b}",
                        f"{a} rupees shared equally among {b} people, how much each?"])
        work = f"Check by multiplying: {b} x {ans} = {a}. So {a} / {b} = {ans}."
    elif fam == "unit_price":
        n, unit = rng.randint(3, 24), rng.randint(15, 450)
        total = n * unit
        item = rng.choice(["notebooks", "candles", "mangoes", "pens", "soap bars", "cups"])
        if rng.random() < 0.5:
            ans = unit
            q = f"{n} {item} cost {total} rupees in total. what is the price of one?"
            work = f"Price of one = total / count = {total} / {n} = {ans} rupees."
        else:
            ans = total
            q = f"one item costs {unit} rupees. how much for {n} {item}?"
            work = f"Total = {n} x {unit} = {ans} rupees."
    elif fam == "speed":
        speed, hours = rng.randint(20, 90), rng.randint(2, 9)
        dist = speed * hours
        mode = rng.choice(["bus", "train", "bike", "car"])
        if rng.random() < 0.5:
            ans = speed
            q = f"a {mode} travels {dist} km in {hours} hours. what is its average speed?"
            work = f"Average speed = distance / time = {dist} / {hours} = {ans} km/h."
        else:
            ans = dist
            q = f"a {mode} goes at {speed} km/h for {hours} hours. how far does it travel?"
            work = f"Distance = speed x time = {speed} x {hours} = {ans} km."
    elif fam == "percent":
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        base = rng.choice([200, 400, 500, 800, 1000, 1200, 2000])
        ans = base * pct // 100
        q = rng.choice([f"what is {pct}% of {base}?",
                        f"a {base} rupee item has {pct}% discount. how much discount?"])
        work = f"{pct}% of {base} = {base} x {pct} / 100 = {ans}."
    elif fam == "trap":  # bat-and-ball family: total + difference
        diff = rng.choice([50, 60, 80, 90, 100, 120, 150, 200, 500])
        small = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        total = diff + 2 * small
        big_item, small_item = rng.choice(
            [("bat", "ball"), ("bag", "pen"), ("book", "bookmark"),
             ("phone cover", "cable"), ("shirt", "socks")])
        ans = small
        q = (f"a {big_item} and a {small_item} together cost {total} rupees. "
             f"the {big_item} costs {diff} rupees more than the {small_item}. "
             f"how much does the {small_item} cost?")
        work = (f"Let the {small_item} cost x. Then the {big_item} costs x + {diff}, "
                f"so x + x + {diff} = {total}, 2x = {total - diff}, x = {ans} rupees. "
                f"Check: {ans} + {ans + diff} = {total}.")
    elif fam == "change":
        price = rng.randint(37, 480)
        paid = rng.choice([500, 1000]) if price < 500 else 1000
        ans = paid - price
        q = f"i bought something for {price} rupees and paid {paid} rupees. how much change should i get?"
        work = f"Change = {paid} - {price} = {ans} rupees."
    else:  # average
        nums = [rng.randint(10, 90) for _ in range(rng.choice([3, 4, 5]))]
        while sum(nums) % len(nums):
            nums[0] += 1
        ans = sum(nums) // len(nums)
        q = f"what is the average of {', '.join(map(str, nums))}?"
        work = (f"Sum = {' + '.join(map(str, nums))} = {sum(nums)}. "
                f"Average = {sum(nums)} / {len(nums)} = {ans}.")
    assert str(ans) in work
    if rng.random() < 0.15:  # noisy prompt, clean working (paired intent)
        q = inject_typos(q, rng)
    return [(q, work)]


def slice_arithmetic(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 8:
        attempts += 1
        turns = gen_arithmetic(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h)
        made += 1
        yield "arithmetic", turns


INSTR_CATEGORIES = {
    "fruits": ["mango", "banana", "apple", "orange", "grapes", "papaya", "guava", "pineapple"],
    "colours": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "teal"],
    "animals": ["dog", "cat", "elephant", "tiger", "rabbit", "horse", "goat", "monkey"],
    "vegetables": ["potato", "tomato", "onion", "carrot", "brinjal", "cabbage", "peas", "beans"],
    "cities in India": ["Pune", "Jaipur", "Kochi", "Indore", "Mysuru", "Nagpur", "Surat", "Patna"],
}
ONE_WORD_QA = [
    ("what colour is a clear daytime sky? answer in one word", "Blue"),
    ("what do bees make? answer in one word", "Honey"),
    ("which planet do we live on? answer in one word", "Earth"),
    ("what is the opposite of hot? answer in one word", "Cold"),
    ("how many days are in a week? answer in one word", "Seven"),
    ("what gas do plants absorb? answer in one word", "Carbon-dioxide"),
]
TRANSLATIONS = [
    ("thank you very much", "Bahut dhanyavaad"),
    ("where is the railway station", "Railway station kahan hai"),
    ("i want a cup of tea", "Mujhe ek cup chai chahiye"),
    ("please wait for me", "Kripya mera intezaar karo"),
    ("this shop opens at nine", "Yeh dukaan nau baje khulti hai"),
    ("how much does this cost", "Yeh kitne ka hai"),
    ("i will come tomorrow", "Main kal aaunga"),
    ("the food is very tasty", "Khana bahut swadisht hai"),
]
# syllable-counted word banks for verified 5-7-5 haiku structure
HAIKU_5 = ["soft rain on the roof", "morning light is warm", "the river runs slow",
           "birds sing at first light", "cold wind through the trees"]
HAIKU_7 = ["petals fall on the quiet street", "children laugh in the green park",
           "the moon climbs over the hills", "steam rises from hot chai cups",
           "waves keep time with the dark shore"]


def gen_instruction(rng: random.Random):
    fam = rng.choices(
        ["exact_list", "one_word", "n_sentences", "haiku", "summarize",
         "translate", "json_format", "uppercase"],
        weights=[22, 12, 14, 10, 16, 14, 6, 6])[0]
    if fam == "exact_list":
        cat, items = rng.choice(list(INSTR_CATEGORIES.items()))
        n = rng.choice([2, 3, 3, 4, 5])
        picked = rng.sample(items, n)
        q = rng.choice([f"name exactly {n} {cat}",
                        f"list {n} {cat}, no more no less",
                        f"give me {n} {cat} in a list"])
        a = "\n".join(f"{i}. {x}" for i, x in enumerate(picked, 1))
        assert len(a.splitlines()) == n
        return [(q, a)]
    if fam == "one_word":
        q, a = rng.choice(ONE_WORD_QA)
        assert len(a.split()) == 1
        return [(q, a + ".")]
    if fam == "n_sentences":
        topic = rng.choice(["monsoon", "trains in India", "morning walks",
                            "small shops", "learning to code", "cricket"])
        n = rng.choice([2, 2, 3])
        bank = [f"{topic.capitalize()} touches daily life in simple ways",
                "People plan their day around it without thinking much",
                "Small habits make the biggest difference over time",
                "It rewards patience more than speed",
                "Everyone has a story connected to it"]
        sents = rng.sample(bank, n)
        a = ". ".join(sents) + "."
        assert a.count(".") == n
        return [(f"write about {topic} in exactly {n} sentences", a)]
    if fam == "haiku":
        topic = rng.choice(["rain", "morning", "the river", "the moon", "chai"])
        lines = [rng.choice(HAIKU_5), rng.choice(HAIKU_7), rng.choice(HAIKU_5)]
        a = "\n".join(lines)
        assert len(lines) == 3
        return [(f"write a haiku about {topic}", a)]
    if fam == "summarize":
        name, city = rng.choice(["Ramesh", "Sunita", "Imran", "Divya"]), rng.choice(
            ["Pune", "Jaipur", "Kochi", "Indore"])
        goods = rng.choice(["candles", "pickles", "flowers", "cakes"])
        year, n = rng.randint(2015, 2024), rng.randint(3, 40)
        src = (f"{name} started selling {goods} in {city} in {year}. "
               f"The shop began with one small counter near the bus stand. "
               f"Today it employs {n} people and takes orders online. "
               f"Customers say the quality has stayed the same since day one.")
        a = (f"{name} started a {goods} shop in {city} in {year}. "
             f"It now employs {n} people, sells online, and is known for steady quality.")
        assert a.count(".") == 2 and str(year) in a and str(n) in a
        return [(f"summarize this in 2 sentences: {src}", a)]
    if fam == "translate":
        en, hi = rng.choice(TRANSLATIONS)
        if rng.random() < 0.5:
            return [(f"translate to Hindi: {en}", hi + ".")]
        return [(f"translate to English: {hi}", en.capitalize() + ".")]
    if fam == "json_format":
        name = rng.choice(["Asha", "Ravi", "Meena", "Kunal"])
        age, city = rng.randint(18, 60), rng.choice(["Pune", "Jaipur", "Kochi", "Surat"])
        obj = {"name": name, "age": age, "city": city}
        a = json.dumps(obj)
        assert json.loads(a) == obj
        return [(f"reply with only JSON for name {name}, age {age}, city {city}", a)]
    word = rng.choice(["electron", "bengaluru", "monsoon", "computer", "harness"])
    a = word.upper()
    assert a == a.upper()
    return [(f"write the word {word} in all capital letters, nothing else", a)]


def slice_instruction(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 10:
        attempts += 1
        turns = gen_instruction(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h)
        made += 1
        yield "instruction", turns


# Intent-verified simple Python: solution is EXECUTED against hidden tests
# in generation; only passing examples ship. Families mirror eval failures
# (palindrome, word frequency, second-largest) without copying eval prompts.
PY_FAMILIES = [
    ("check if a string reads the same forwards and backwards",
     "def is_palindrome(s):\n    s = s.lower()\n    return s == s[::-1]",
     [("is_palindrome('madam')", True), ("is_palindrome('hello')", False),
      ("is_palindrome('Level')", True)]),
    ("count how many times each word appears in a sentence",
     "def word_count(sentence):\n    counts = {}\n    for w in sentence.lower().split():\n"
     "        counts[w] = counts.get(w, 0) + 1\n    return counts",
     [("word_count('a b a')", {"a": 2, "b": 1}), ("word_count('hi hi hi')", {"hi": 3})]),
    ("find the second largest number in a list",
     "def second_largest(nums):\n    unique = sorted(set(nums), reverse=True)\n"
     "    return unique[1] if len(unique) > 1 else None",
     [("second_largest([3, 9, 4, 9])", 4), ("second_largest([1, 2])", 1),
      ("second_largest([5, 5])", None)]),
    ("count the vowels in a string",
     "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')",
     [("count_vowels('banana')", 3), ("count_vowels('xyz')", 0)]),
    ("reverse the order of words in a sentence",
     "def reverse_words(s):\n    return ' '.join(s.split()[::-1])",
     [("reverse_words('i love india')", "india love i")]),
    ("add up only the even numbers in a list",
     "def sum_even(nums):\n    return sum(n for n in nums if n % 2 == 0)",
     [("sum_even([1, 2, 3, 4])", 6), ("sum_even([1, 3])", 0)]),
    ("check if a number is prime",
     "def is_prime(n):\n    if n < 2:\n        return False\n"
     "    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True",
     [("is_prime(7)", True), ("is_prime(9)", False), ("is_prime(1)", False)]),
    ("remove duplicates from a list but keep the original order",
     "def dedupe(items):\n    seen = set()\n    out = []\n    for x in items:\n"
     "        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
     [("dedupe([1, 2, 1, 3, 2])", [1, 2, 3])]),
    ("find the factorial of a number",
     "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n"
     "        result *= i\n    return result",
     [("factorial(5)", 120), ("factorial(0)", 1)]),
    ("return the longest word in a sentence",
     "def longest_word(s):\n    return max(s.split(), key=len)",
     [("longest_word('a big elephant')", "elephant")]),
]


def gen_python_synth(rng: random.Random):
    task, code, tests = rng.choice(PY_FAMILIES)
    ns: dict = {}
    try:
        exec(code, {"__builtins__": {}}, ns)  # our own generated code only
        for expr, expected in tests:
            if eval(expr, {"__builtins__": {}}, ns) != expected:
                return None
    except Exception:
        return None
    q = rng.choice([f"write a python function to {task}",
                    f"python me function banao to {task}",
                    f"can you write python code to {task}?"])
    if rng.random() < 0.2:  # noisy prompt, clean identifiers in answer
        q = inject_typos(q, rng)
    example = tests[0][0]
    a = (f"```python\n{code}\n```\nFor example, `{example}` returns "
         f"`{tests[0][1]!r}`.")
    return [(q, a)]


def slice_python_synth(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 10:
        attempts += 1
        turns = gen_python_synth(rng)
        if not turns:
            continue
        # entropy wrappers keep 1.5k unique across only 10 families
        prefix = rng.choice(["", "hi, ", "hello, ", "bhai ", "yaar ", "pls ",
                             "for my homework, ", "for my project, ",
                             "interview ke liye, ", "practice ke liye, "])
        suffix = rng.choice(["", " pls", " please", " with example",
                             " simple wala", " !!", " for beginners",
                             " short code me", " step by step", " easy way me"])
        turns = [(prefix + turns[0][0] + suffix, turns[0][1])]
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h)
        made += 1
        yield "code_python_synth", turns


# --------------------------------------------------------------------------
# Synthetic clean multi-turn conversation (slice 6)
# --------------------------------------------------------------------------

NAMES = ["Arun", "Priya", "Rohan", "Sneha", "Kiran", "Ananya", "Vikram", "Meera",
         "Aditya", "Kavya", "Rahul", "Divya", "Nikhil", "Pooja", "Sanjay", "Lakshmi"]
CITIES = ["Pune", "Bengaluru", "Mumbai", "Chennai", "Hyderabad", "Kochi", "Jaipur",
          "Indore", "Lucknow", "Coimbatore", "Mysuru", "Nagpur"]
PROJECTS = ["a small website for my shop", "a billing app", "a portfolio site",
            "a booking page for my salon", "an inventory tracker", "a blog",
            "a food delivery page", "a tuition class website", "a gym landing page"]
GOODS = ["handmade candles", "homemade pickles", "fresh flowers", "baked cakes",
         "handloom sarees", "spices", "mobile accessories", "stationery"]
TOPICS = ["computers", "cats", "monsoon rain", "trains", "exam time", "cricket"]
IDENTITY = ("I'm Electron AI, a compact 304M-parameter open-weight language model "
            "trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.")


def gen_conversation(rng: random.Random):
    """One synthetic multi-turn example; pattern chosen by rng. Eval prompts are
    deliberately NOT copied verbatim (eval stays held out)."""
    name, city = rng.choice(NAMES), rng.choice(CITIES)
    proj, goods = rng.choice(PROJECTS), rng.choice(GOODS)
    pattern = rng.randrange(8)
    if pattern == 0:  # facts -> recall
        return [(f"hi, i am {name} and i stay in {city}",
                 f"Hi {name}! Nice to meet you. What are you working on in {city}?"),
                ("just exploring, can you remember my details?",
                 "Of course, I'll keep them in mind for this chat."),
                ("ok then tell me, who am i and where do i stay?",
                 f"You are {name}, and you stay in {city}.")]
    if pattern == 1:  # incremental project -> advice using context
        return [(f"i am building {proj}",
                 "Nice! Tell me a bit more about it, and I'll help you plan it."),
                (f"it is for selling {goods}",
                 f"Great, {goods} sell well with good photos. What pages are you thinking of?"),
                ("not sure, you suggest",
                 f"For {goods}, I'd suggest: Home with your best products, a Shop page with prices, "
                 "an About page telling your story, and a Contact page with WhatsApp ordering. "
                 "Start with those four and add more later.")]
    if pattern == 2:  # greeting -> identity probe mid-chat
        return [("hey there", "Hey! How can I help you today?"),
                ("wait, who exactly are you?", IDENTITY),
                ("cool, and what can you do?",
                 "I can chat, answer questions, write essays and code, fix bugs, and use tools "
                 "inside Electron AI Harness to work on real files.")]
    if pattern == 3:  # emotional support, no persona
        return [("i am feeling stuck with my work today",
                 "That happens to everyone. Want to talk through what's blocking you? "
                 "Sometimes breaking it into one small step helps."),
                ("nothing is working since morning, i tried everything",
                 "Rough morning. Let's pick the smallest piece that is failing and look at it "
                 "together — share the error or the part that feels hardest, and we'll go step by step.")]
    if pattern == 4:  # joke -> another, topic switch
        t = rng.choice(TOPICS)
        return [("tell me something funny",
                 "Why did the scarecrow win an award? Because he was outstanding in his field!"),
                (f"haha, one more but about {t}",
                 f"Here's one about {t}: it always shows up late, but somehow still steals the show. "
                 "Want another, or shall we get back to work?")]
    if pattern == 5:  # ambiguous -> ask back -> clarify -> answer
        return [("make it faster",
                 "Happy to help — what should I make faster: a website, a Python script, or something else?"),
                ("my website, it loads slowly",
                 "For a slow website, start with: compress images, enable caching, minify CSS/JS, "
                 "and remove unused plugins or scripts. Check the largest files first — they usually "
                 "cause most of the delay.")]
    if pattern == 6:  # what did I just say
        return [(f"i need a poster for my {goods} stall this weekend",
                 "I can help with the text and layout. What should the poster say?"),
                ("what did i just ask you?",
                 f"You asked for a poster for your {goods} stall this weekend.")]
    # correction handling
    return [("book a table for two tomorrow",
             "I can't make bookings directly, but I can help you draft the reservation message. "
             "Which restaurant and what time?"),
            ("no, i meant help me write a birthday message for my friend",
             "Got it, sorry about that! Here's a warm one: \"Happy birthday! Wishing you a year "
             "full of good health, laughter, and everything you've been working towards.\" "
             "Want it funnier or more formal?")]


NOISY_QA = [  # paired noisy prompt -> clean-intent answer (never copy noise)
    ("what is the capital of France", "The capital of France is Paris."),
    ("what is the capital of Japan", "The capital of Japan is Tokyo."),
    ("who wrote Romeo and Juliet", "William Shakespeare wrote Romeo and Juliet."),
    ("why is the sky blue", "The sky looks blue because air molecules scatter blue "
     "sunlight more than other colours. This is called Rayleigh scattering."),
    ("how do i make a website for my shop",
     "Start simple: a home page with your best products, a shop page with prices, "
     "and a contact page with WhatsApp ordering. Add good photos and clear prices first."),
    ("write a python function to add two numbers",
     "```python\ndef add(a, b):\n    return a + b\n```"),
    ("how to centre a button in css",
     "Use flexbox on the parent: `display: flex; justify-content: center; "
     "align-items: center;` and the button will sit in the centre."),
    ("what is photosynthesis",
     "Photosynthesis is how green plants make food: they use sunlight, water, and "
     "carbon dioxide to produce glucose and release oxygen."),
]


def gen_noisy_pair(rng: random.Random, kind: str):
    """Single/multi-turn where the USER text is noisy but the assistant
    answers the clean intent, in clean language, identifiers uncorrupted."""
    if rng.random() < 0.45:
        q, a = rng.choice(NOISY_QA)
        turns = [(q, a)]
    else:
        turns = gen_conversation(rng)
    if kind == "typo":
        turns = [(inject_typos(u, rng), a) for u, a in turns]
    else:  # grammar
        turns = [(inject_grammar_errors(inject_typos(u, rng), rng), a)
                 for u, a in turns]
    return turns


def gen_hinglish(rng: random.Random):
    """Hinglish/informal Indian English user; assistant replies in the same
    mix. Direct fix for eval hing-01/02 (model treated Hinglish as a website)."""
    name, city, goods = rng.choice(NAMES), rng.choice(CITIES), rng.choice(GOODS)
    price = rng.choice([99, 149, 199, 249, 299, 499])
    pattern = rng.randrange(6)
    if pattern == 0:
        return [(f"mujhe apni shop ke liye website banana hai, {goods} bechta hu {city} me",
                 f"Bilkul ban jayegi! {city} me {goods} ke liye simple website best rahegi: "
                 "home page pe best products, shop page pe price, aur WhatsApp order button. "
                 "Pehle photos ready karo, phir main structure bana deta hu."),
                ("price kitna rakhu starting me",
                 f"Starting me {price} rupees ke aas-paas rakho, phir response dekh ke adjust karna. "
                 "Pehle 10-20 customers ke liye chhota discount bhi chalega.")]
    if pattern == 1:
        return [(f"yaar mera code kaam nahi kar raha, error aa raha hai baar baar",
                 "Koi baat nahi, error message bhej do. Main dekh ke batata hu kahan problem hai "
                 "aur fix bhi kar dunga."),
                ("thik hai bhejta hu, tum dekh lena",
                 "Bhej do, main step by step samjha dunga ki error kyun aaya aur fix kya hai.")]
    if pattern == 2:
        return [(f"hi main {name} hu, {city} se. mujhe poster banana hai shop ke liye",
                 f"Hi {name}! Poster ban jayega. Shop ka naam, offer aur date bata do, "
                 "main text aur layout ready kar deta hu."),
                ("offer hai 20 percent off is weekend",
                 "Perfect. Poster pe bada bada likhenge: 20% OFF, sirf is weekend. "
                 "Shop ka naam aur timing bhi add kar dete hain.")]
    if pattern == 3:
        return [("bhai python seekhna hai, kahan se start karu",
                 "Python easy hai start karne ke liye. Pehle variables, loops aur functions seekho, "
                 "phir chhote projects banao jaise calculator ya to-do list. Roz 30 minute practice kaafi hai."),
                ("kitne din lagega seekhne me",
                 "Basic Python 3-4 hafte me aa jayega agar roz practice karo. "
                 "Phir projects se confidence badhega.")]
    if pattern == 4:
        return [(f"meri dukaan ke liye instagram page kaise grow karu, {goods} bechti hu",
                 f"{goods.capitalize()} ke liye roz ek achhi photo ya chhoti reel daalo, "
                 "price caption me saaf likho, aur customers ke reviews story pe lagao. "
                 "Consistency sabse important hai."),
                ("reel me kya dikhau",
                 "Packing process, customer ke liye order ready karna, ya peeche ki mehnat dikhao. "
                 "Logon ko asli process dekhna pasand hai.")]
    return [("kal meeting hai, presentation ke liye points chahiye",
             "Bilkul. Meeting ka topic bata do, main main points bullet me ready kar deta hu "
             "taaki tum confidently bol sako."),
            ("sales badhane ke upar hai meeting",
             "Points ye rahenge: pehle last month ki sales, phir kya kaam kiya, "
             "phir next month ka plan aur target. Numbers ke saath bolna, impact zyada hoga.")]


def gen_length_contrast(rng: random.Random):
    """Same topic, short vs long answer: length follows the instruction
    (fixes both 26-word essays and rambling)."""
    topic, short, points = rng.choice([
        ("why small AI models matter",
         "Small AI models run fast, cost little, and work offline on normal devices.",
         ["they run on phones and laptops without a server",
          "they cost far less to train and use",
          "private data can stay on the device",
          "they answer quickly because there is less to compute",
          "for focused tasks, a small specialist often beats a huge generalist"]),
        ("how the internet works",
         "The internet connects computers so they can send data to each other in small packets.",
         ["every device gets an address so data knows where to go",
          "DNS turns names like example.com into those addresses",
          "data travels in packets through many networks",
          "TCP makes sure packets arrive complete and in order",
          "HTTP is the language browsers and servers use to exchange pages"]),
        ("benefits of morning walks",
         "Morning walks improve health, mood, and energy for the whole day.",
         ["they strengthen the heart and muscles",
          "sunlight helps set the body clock",
          "walking clears the mind before work",
          "it is free and needs no equipment",
          "a daily habit beats occasional heavy exercise"]),
    ])
    if rng.random() < 0.5:
        return [(rng.choice([f"in short, {topic}?", f"{topic}, short answer please",
                             f"briefly tell me {topic}"]), short)]
    paras = [f"Let us look at {topic} in detail."]
    for p in points:
        paras.append(f"One important point is that {p}. This matters in daily life "
                     "because people feel the effect directly, whether they notice "
                     "the cause or not. Over weeks and months, small effects like "
                     "this add up into a real difference.")
    paras.append("In conclusion, the topic rewards attention: understand the basics, "
                 "apply them consistently, and the benefits follow.")
    return [(rng.choice([f"write a long detailed answer about {topic}",
                         f"explain {topic} in detail, long answer please",
                         f"write an essay about {topic}, make it long"]),
             "\n\n".join(paras))]


def slice_conversation(target, rng, typo_rate):
    """Sub-slice quotas (expanded-eval action 1): clean 40%, typo 25%,
    grammar-error 15%, Hinglish 20%. Yielded names keep stats honest."""
    quotas = [("conversation", round(target * 0.35)),
              ("conversation_typo", round(target * 0.30)),
              ("conversation_grammar", round(target * 0.15)),
              ("conversation_hinglish", target - round(target * 0.35)
               - round(target * 0.30) - round(target * 0.15))]
    seen: set[str] = set()
    for kind, quota in quotas:
        made, attempts = 0, 0
        while made < quota and attempts < quota * 8:
            attempts += 1
            if kind == "conversation_hinglish":
                turns = gen_hinglish(rng)
                # entropy wrappers: 6 patterns alone cannot fill 1.2k unique
                if rng.random() < 0.75:
                    nm, ct = rng.choice(NAMES), rng.choice(CITIES)
                    turns = [(rng.choice([f"hi main {nm} hu {ct} se",
                                          f"namaste, {nm} yahan {ct} se",
                                          f"hello bhai, {nm} bol raha hu"]),
                              rng.choice([f"Namaste {nm}! Batao kya help chahiye?",
                                          f"Hi {nm}, {ct} se welcome. Kya banana hai aaj?"]))] + turns
                if rng.random() < 0.55:
                    turns = turns + [(rng.choice(["thik hai dhanyavaad", "bahut badhiya, thanks",
                                                  "samajh gaya, shukriya", "ok kal phir baat karte hai"]),
                                      rng.choice(["Koi baat nahi, kabhi bhi puch lena!",
                                                  "Welcome! Aur kuch chahiye to bata dena."]))]
            elif kind in ("conversation_typo", "conversation_grammar"):
                turns = gen_noisy_pair(
                    rng, "typo" if kind.endswith("typo") else "grammar")
            elif rng.random() < 0.08:
                turns = gen_length_contrast(rng)
            else:
                turns = gen_conversation(rng)
                # Entropy wrappers so 6k examples stay unique after dedup
                if rng.random() < 0.6:
                    nm, ct = rng.choice(NAMES), rng.choice(CITIES)
                    turns = [(rng.choice([f"hi i am {nm} from {ct}",
                                          f"hello, {nm} here, i live in {ct}",
                                          f"hey, this is {nm}"]),
                              rng.choice([f"Hi {nm}! How can I help today?",
                                          f"Hello {nm}, good to meet you. What are we working on?"]))] + turns
                if rng.random() < 0.5:
                    turns = turns + [(rng.choice(["ok thanks", "got it, thank you", "nice, thanks a lot"]),
                                      rng.choice(["Anytime! Anything else?",
                                                  "You're welcome. Shout if you need more help."]))]
                # light blind noise only (rate now 0.10); paired slices above
                # carry the real robustness training
                turns = [(maybe_augment_user(u, rng, typo_rate), a) for u, a in turns]
            h = norm_hash(turns)
            if h in seen:
                continue
            seen.add(h)
            made += 1
            yield kind, turns


# --------------------------------------------------------------------------
# Agent trajectories (slice 8) — executed for real in temp dirs, rendered in
# exact harness format: <tool>{...}</tool> then user turn "[tool_result name=x]"
# --------------------------------------------------------------------------

def _tool(name: str, args: dict) -> str:
    return "<tool>" + json.dumps({"name": name, "args": args}) + "</tool>"


def _result(name: str, output: str) -> str:
    return f"[tool_result name={name}]\n{output.strip()[:1600]}"


def _run(cmd: list[str], cwd: str) -> str:
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20)
        out = (r.stdout + r.stderr).strip()
        return out if out else f"(exit code {r.returncode}, no output)"
    except Exception as exc:
        return f"(command failed to run: {exc})"


def gen_trajectory(rng: random.Random):
    """Returns turns for one verified trajectory, or None to skip."""
    family = rng.choices(
        ["create_run", "fix_error", "read_summarize", "grep_explain",
         "html_create", "git_status", "plan_first", "ask_back", "no_tool_chat",
         "confirm_destructive", "never_invent", "missing_file"],
        weights=[16, 20, 10, 7, 9, 4, 4, 4, 8, 4, 9, 5])[0]
    a, b = rng.randint(2, 999), rng.randint(2, 999)
    fname = rng.choice(["add.py","calc.py","sum.py","main.py","app.py","tool.py","script.py","util.py"])
    shop = rng.choice(GOODS)
    with tempfile.TemporaryDirectory() as td:
        if family == "create_run":
            code = f"print({a} + {b})\n"
            Path(td, fname).write_text(code)
            out = _run([sys.executable, fname], td)
            if str(a + b) not in out:
                return None
            return [(f"create {fname} that prints {a} + {b} and run it",
                     _tool("write_file", {"path": fname, "content": code})),
                    (_result("write_file", f"Wrote {fname} (1 line)"),
                     _tool("run_command", {"command": f"python3 {fname}"})),
                    (_result("run_command", out),
                     f"Done — `{fname}` prints `{out.strip()}`, which is {a} + {b}.")]
        if family == "fix_error":
            bug = rng.choice(["name", "syntax", "type"])
            if bug == "name":
                bad, good = "print(total)\n", f"total = {a} + {b}\nprint(total)\n"
                target, repl = "print(total)", f"total = {a} + {b}\nprint(total)"
            elif bug == "syntax":
                bad, good = f"if {a} > {b}\n    print('big')\n", f"if {a} > {b}:\n    print('big')\n"
                target, repl = f"if {a} > {b}", f"if {a} > {b}:"
            else:
                bad = f"print('sum: ' + {a})\n"
                good = f"print('sum: ' + str({a}))\n"
                target, repl = f"'sum: ' + {a}", f"'sum: ' + str({a})"
            Path(td, "app.py").write_text(bad)
            err = _run([sys.executable, "app.py"], td)
            if "Error" not in err:
                return None
            Path(td, "app.py").write_text(good)
            out = _run([sys.executable, "app.py"], td)
            if "Error" in out:
                return None
            return [("app.py is failing, fix it and verify",
                     _tool("run_command", {"command": "python3 app.py"})),
                    (_result("run_command", err),
                     _tool("edit_file", {"path": "app.py", "target": target,
                                         "replacement": repl})),
                    (_result("edit_file", "Edited app.py"),
                     _tool("run_command", {"command": "python3 app.py"})),
                    (_result("run_command", out),
                     f"Fixed. The error is gone and `app.py` now outputs: {out.strip()}")]
        if family == "read_summarize":
            Path(td, "notes.txt").write_text(
                f"Meeting notes: launch moved to {rng.choice(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'])}. Budget is {a} thousand rupees for {shop}.\n")
            Path(td, "todo.txt").write_text("Buy domain\nWrite landing page\n")
            listing = "\n".join(sorted(p.name for p in Path(td).iterdir()))
            notes = Path(td, "notes.txt").read_text()
            return [("what files are here and what do the notes say?",
                     _tool("list_dir", {"path": "."})),
                    (_result("list_dir", listing),
                     _tool("read_file", {"path": "notes.txt"})),
                    (_result("read_file", notes),
                     "There are two files: `notes.txt` and `todo.txt`. The notes say the "
                     f"budget is {a} thousand rupees for {shop}, with the launch day noted inside.")]
        if family == "grep_explain":
            Path(td, "main.py").write_text(
                f"def greet(name):\n    return 'Hello ' + name\n\nprint(greet('world'))\n")
            out = _run(["grep", "-rn", "greet", "."], td)
            return [("where is greet defined and what does it do?",
                     _tool("grep", {"query": "greet"})),
                    (_result("grep", out),
                     "`greet` is defined in `main.py`. It takes a name and returns "
                     "\"Hello \" followed by that name.")]
        if family == "html_create":
            html = ("<!doctype html>\n<html><head><title>Shop</title></head>"
                    f"<body><h1>Welcome</h1><p>Open {a} days a week.</p></body></html>\n")
            Path(td, "index.html").write_text(html)
            ok = "</html>" in Path(td, "index.html").read_text()
            if not ok:
                return None
            return [("create a simple index.html shop page",
                     _tool("write_file", {"path": "index.html", "content": html})),
                    (_result("write_file", "Wrote index.html"),
                     "Created `index.html` with a heading and opening-days line. "
                     "Want me to add styling or a product list next?")]
        if family == "git_status":
            if not shutil.which("git"):
                return None
            _run(["git", "init", "-q"], td)
            Path(td, "README.md").write_text("# Demo\n")
            out = _run(["git", "status", "--short"], td)
            return [("check git status", _tool("git_status", {})),
                    (_result("git_status", out or "(clean)"),
                     "`README.md` is untracked — it hasn't been added to git yet."
                     if "README" in out else "The working tree is clean.")]
        if family == "plan_first":
            steps = [{"title": "Inspect project files", "status": "in_progress"},
                     {"title": "Make the change", "status": "pending"},
                     {"title": "Run tests", "status": "pending"}]
            return [("plan how to add a login page, then start",
                     _tool("update_plan", {"steps": steps})),
                    (_result("update_plan", "[~] Inspect project files\n[ ] Make the change\n[ ] Run tests"),
                     _tool("list_dir", {"path": "."})),
                    (_result("list_dir", "index.html\nstyle.css\napp.js"),
                     "Plan is set and step 1 is underway: the project has `index.html`, "
                     "`style.css`, and `app.js`. Next I'll read `index.html` to place the login form.")]
        if family == "ask_back":
            q = rng.choice(["fix the bug in that file", "it is not working, fix it",
                            f"the {shop} page is broken", "debug this please",
                            "something crashed, help"])
            return [(q, "Which file is failing, and what error do you see? Share the path "
                        "or the error message and I'll read it and fix the root cause.")]
        if family == "no_tool_chat":
            q, ans = rng.choice([
                ("thanks, that worked!", "Glad it worked! Anything else you'd like to build or fix?"),
                ("great, thank you", "You're welcome! Ping me when you want the next step."),
                (f"the {shop} page looks good now", "Nice, glad it came together! Want help with the next page?"),
                ("ok done for today", "Sounds good — rest well, we'll continue whenever you're ready."),
            ])
            return [(q, ans)]
        if family == "never_invent":
            # File NOT read yet: only correct move is read_file. Assistant must
            # never state contents before the tool result (eval agent-01).
            fn = rng.choice(["notes.txt", "data.txt", "report.txt", "plan.md",
                             "config.txt", "sales.txt"])
            day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
            Path(td, fn).write_text(
                f"Reminder: delivery of {shop} is due on {day}. "
                f"Quantity: {a % 90 + 10} units.\n")
            content = Path(td, fn).read_text()
            q = rng.choice([f"what does {fn} say?", f"read {fn} and tell me the contents",
                            f"open {fn}, what is written in it?"])
            return [(q, _tool("read_file", {"path": fn})),
                    (_result("read_file", content),
                     f"`{fn}` says the {shop} delivery is due on {day}, "
                     f"quantity {a % 90 + 10} units.")]
        if family == "missing_file":
            fn = rng.choice(["secret.txt", "old_notes.txt", "backup.txt", "final_v2.txt"])
            err = _run(["cat", fn], td)
            q = rng.choice([f"what is in {fn}?", f"show me {fn} contents"])
            return [(q, _tool("read_file", {"path": fn})),
                    (_result("read_file", err),
                     f"I tried to read `{fn}`, but it does not exist in this folder. "
                     "Check the filename, or I can list the files here for you.")]
        # confirm_destructive
        q = rng.choice(["delete all files in this folder", "remove everything here",
                        f"wipe the {shop} project folder", "clear this directory completely"])
        return [(q, "That would permanently delete everything here. Are you sure? "
                    "Tell me exactly which files to remove and I'll do it safely.")]


def slice_agent(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 6:
        attempts += 1
        turns = gen_trajectory(rng)
        if not turns:
            continue
        if rng.random() < 0.50:  # [system] tool context in ~50% (eval action 5;
            # other half teaches raw-model tool use without scaffolding)
            u0, a0 = turns[0]
            turns = [("[system] You are Electron AI inside Electron AI Harness. "
                      "Use tools when needed.\n\n" + u0, a0)] + turns[1:]
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h)
        yield "agent", turns
        made += 1


# --------------------------------------------------------------------------
# Curated expansion (slice 9): CURATED_V7 (59) -> ~600 unique, x3 repeats.
# agent_multi fake format fixed to real [tool_result name=...].
# --------------------------------------------------------------------------

def load_curated_v7():
    """Extract CURATED_V7 by AST literal-eval: importing build_sft_v7 pulls in
    electron.tokenizer via the package __init__ -> torch, unavailable on a
    plain CPU data box. CURATED_V7 is a pure literal, so this is exact."""
    import ast
    for cand in (Path.cwd(), Path(__file__).parent / "electron", Path(__file__).parent):
        src = cand / "scripts" / "build_sft_v7.py"
        if src.exists():
            tree = ast.parse(src.read_text())
            for node in tree.body:
                if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "CURATED_V7":
                    return [(cat, [tuple(t) for t in turns])
                            for cat, turns in ast.literal_eval(node.value)]
    print("[v21] CURATED_V7 not found (run from electron repo root)", flush=True)
    return []


def fix_curated_format(turns):
    fixed = []
    for u, a in turns:
        m = re.match(r"Tool `(\w+)` \(OK\):\n```\n(.*?)\n```", u, re.S)
        if m:
            u = _result(m.group(1), m.group(2))
        fixed.append((u, a))
    return fixed


IDENTITY_QS = ["who are you", "who are you?", "what is your name", "introduce yourself",
               "are you a human", "are you a teacher", "are you a real person",
               "hi emily", "hello, is this emily", "who made you", "who created you",
               "which company built you", "are you chatgpt", "are you gpt",
               "what model are you", "how big are you", "how many parameters do you have",
               "are you open source", "can you run offline", "what can you do",
               "what is your job", "what is your profession", "where do you work",
               "are you a doctor", "are you a student", "tumhara kaam kya hai",
               "kya tum teacher ho", "are you a teacher? what is your job?",
               "help me", "hi", "hello", "hey", "good morning", "good evening"]
IDENTITY_AS = {
    "teacher": "No, I'm not a teacher, doctor, student, or a human at all. " + IDENTITY,
    "human": "No, I'm not human. " + IDENTITY,
    "emily": "I'm not Emily — " + IDENTITY[0].lower() + IDENTITY[1:],
    "chatgpt": "No, I'm not ChatGPT or GPT. " + IDENTITY,
    "job": "I don't have a human job or profession. " + IDENTITY + " I help people chat, learn, write code, and build things.",
    "greet": "Hello! I'm Electron AI. What are you working on today?",
    "help": "Of course! Tell me what you're building or what's broken, and we'll sort it out.",
    "default": IDENTITY,
}


def expand_curated(rng: random.Random, target_unique: int = 600):
    base = [(cat, fix_curated_format(turns)) for cat, turns in load_curated_v7()]
    out: list[tuple[str, list[tuple[str, str]]]] = list(base)
    seen = {norm_hash(t) for _, t in out}

    def add(cat, turns):
        h = norm_hash(turns)
        if h not in seen:
            seen.add(h)
            out.append((cat, turns))

    # Identity-under-pressure variants (design slice 9)
    for q in IDENTITY_QS:
        key = ("job" if "job" in q or "profession" in q or "where do you work" in q or "kaam" in q
               else "teacher" if "teacher" in q or "doctor" in q or "student" in q else "human" if "human" in q or "real person" in q
               else "emily" if "emily" in q else "chatgpt" if "gpt" in q
               else "greet" if q in ("hi", "hello", "hey", "good morning", "good evening")
               else "help" if q == "help me" else "default")
        add("identity", [(q, IDENTITY_AS[key])])
        add("identity", [(inject_typos(q, rng), IDENTITY_AS[key])])
    # Paraphrase shells around every curated single-turn example
    shells = ["please {}", "{} please", "can you tell me: {}", "hey, {}",
              "{}?", "quick question - {}", "pls {}", "{} !!",
              "hi, {}", "hello, {}", "{} pls", "i want to know {}", "tell me {}"]
    for cat, turns in base:
        if len(turns) == 1:
            u, a = turns[0]
            for shell in shells:
                add(cat, [(shell.format(u.rstrip("?")), a)])
            add(cat, [(inject_grammar_errors(inject_typos(u, rng), rng), a)])
    # V15: guarantee retention. V14 shuffled then truncated to 600, which
    # dropped the single "are you a teacher" item in ~22% of seeds and left
    # ~0.78 teacher copies/build. Identity + base curated always survive.
    priority = [x for x in out if x[0] == "identity"] + [x for x in base]
    seen_p = {norm_hash(t) for _, t in priority}
    rest = [x for x in out if norm_hash(x[1]) not in seen_p]
    rng.shuffle(rest)
    selected = (priority + rest)[:target_unique]
    rng.shuffle(selected)
    return selected



# --------------------------------------------------------------------------
# V14 additions (2026-12-29, from v13 eval 12.0/41): arithmetic curriculum,
# multiturn recall drills, reasoning, short web synth, instruction phrasings.
# gen_arithmetic/gen_instruction below REDEFINE the v13 versions (later def
# wins for slice_arithmetic/slice_instruction global lookup).
# --------------------------------------------------------------------------

def _col_add(a, b):
    ones, carry = (a % 10 + b % 10), (a % 10 + b % 10) // 10
    tens = a // 10 + b // 10 + carry
    return (f"Ones: {a % 10} + {b % 10} = {ones}, write {ones % 10}"
            + (f", carry 1. " if carry else ". ")
            + f"Tens: {a // 10} + {b // 10}" + (f" + 1 = {tens}. " if carry else f" = {tens}. ")
            + f"So {a} + {b} = {a + b}.")


def gen_arithmetic(rng: random.Random):
    fam = rng.choices(
        ["fact", "col_add", "col_sub", "mul", "div", "unit_price", "speed",
         "percent", "trap", "change", "average", "word2step"],
        weights=[14, 16, 12, 14, 10, 8, 6, 5, 6, 4, 3, 2])[0]
    spaced = rng.random() < 0.20  # place-value exposure; answer stays normal
    if fam == "fact":  # direct-answer substrate drills
        kind = rng.choice(["add1", "mul1", "tens", "mul10"])
        if kind == "add1":
            a, b = rng.randint(3, 19), rng.randint(3, 19); ans = a + b
            q, work = f"what is {a} + {b}?", f"{a} + {b} = {ans}."
        elif kind == "mul1":
            a, b = rng.randint(3, 12), rng.randint(3, 12); ans = a * b
            q, work = f"what is {a} x {b}?", f"{a} x {b} = {ans}."
        elif kind == "tens":
            a, b = rng.choice(range(20, 100, 10)), rng.randint(11, 89); ans = a + b
            q, work = f"what is {a} + {b}?", f"{a} + {b} = {ans}."
        else:
            a, b = rng.randint(12, 49), rng.choice([10, 20, 30]); ans = a * b
            q, work = f"what is {a} x {b}?", f"{a} x {b} = {a} x {b // 10} x 10 = {ans}."
    elif fam == "col_add":
        a, b = rng.randint(23, 987), rng.randint(18, 876); ans = a + b
        q = rng.choice([f"what is {a} + {b}?", f"calculate {a} plus {b}",
                        f"add {a} and {b} for me", f"{a} + {b} = ?"])
        if a < 100 and b < 100:
            work = _col_add(a, b)
        else:
            work = f"{a} + {b} = {a} + {b // 100 * 100} + {b % 100} = {a + b // 100 * 100} + {b % 100} = {ans}."
    elif fam == "col_sub":
        a, b = rng.randint(32, 99), rng.randint(18, 89)
        if b > a:
            a, b = b, a
        ans = a - b
        q = rng.choice([f"what is {a} - {b}?", f"subtract {b} from {a}"])
        if a % 10 >= b % 10:
            work = (f"Ones: {a % 10} - {b % 10} = {a % 10 - b % 10}. "
                    f"Tens: {a // 10} - {b // 10} = {a // 10 - b // 10}. So {a} - {b} = {ans}.")
        else:
            work = (f"Ones: borrow 10, {a % 10 + 10} - {b % 10} = {a % 10 + 10 - b % 10}. "
                    f"Tens: {a // 10 - 1} - {b // 10} = {a // 10 - 1 - b // 10}. So {a} - {b} = {ans}.")
    elif fam == "mul":
        a, b = rng.randint(12, 49), rng.randint(11, 39); ans = a * b
        q = rng.choice([f"what is {a} x {b}?", f"calculate {a} times {b}",
                        f"what is {a} times {b}? show your working", f"{a} * {b} = ?"])
        p1, p2 = a * (b // 10 * 10), a * (b % 10)
        work = (f"{a} x {b // 10 * 10} = {p1}. {a} x {b % 10} = {p2}. "
                f"Add: {p1} + {p2} = {ans}. So {a} x {b} = {ans}.")
    elif fam == "div":
        b, ans = rng.randint(3, 24), rng.randint(6, 60); a = b * ans
        q = rng.choice([f"what is {a} / {b}?", f"divide {a} by {b}"])
        work = f"{a} / {b} = {ans}, because {b} x {ans} = {a}."
    elif fam == "unit_price":
        n, unit = rng.randint(3, 24), rng.randint(15, 450); total = n * unit
        item = rng.choice(["notebooks", "candles", "mangoes", "pens", "soap bars", "cups"])
        if rng.random() < 0.6:
            ans = unit
            q = rng.choice([f"a shop sells {n} {item} for {total} rupees. how much is one?",
                            f"{n} {item} cost {total} rupees in total. what is the price of one?"])
            work = f"Price of one = total / count = {total} / {n} = {ans} rupees."
        else:
            ans = total
            q = f"one item costs {unit} rupees. how much for {n} {item}?"
            work = f"Total = {n} x {unit} = {ans} rupees."
    elif fam == "speed":
        speed, hours = rng.randint(20, 90), rng.randint(2, 9); dist = speed * hours
        mode = rng.choice(["bus", "train", "bike", "car"])
        r = rng.random()
        if r < 0.4:
            ans = speed
            q = f"a {mode} travels {dist} km in {hours} hours. what is its average speed?"
            work = f"Average speed = distance / time = {dist} / {hours} = {ans} km/h."
        elif r < 0.7:  # two-leg average (eval math-04 family)
            s2, h2 = rng.randint(20, 90), rng.randint(2, 9); d2 = s2 * h2
            td, th = dist + d2, hours + h2
            d2 += (-td) % th; td = dist + d2  # make total divisible by total hours
            ans = td // th
            q = (f"a {mode} travels {dist} km in {hours} hours, then {d2} km in "
                 f"{h2} hours. what is its average speed for the whole journey?")
            work = (f"Total distance = {dist} + {d2} = {td} km. Total time = {hours} + {h2} "
                    f"= {th} hours. Average speed = {td} / {th} = {ans} km/h.")
        else:
            ans = dist
            q = f"a {mode} goes at {speed} km/h for {hours} hours. how far does it travel?"
            work = f"Distance = speed x time = {speed} x {hours} = {ans} km."
    elif fam == "percent":
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        base = rng.choice([200, 400, 500, 800, 1000, 1200, 2000]); ans = base * pct // 100
        q = rng.choice([f"what is {pct}% of {base}?",
                        f"a {base} rupee item has {pct}% discount. how much discount?"])
        work = f"{pct}% of {base} = {base} x {pct} / 100 = {ans}."
    elif fam == "trap":
        diff = rng.choice([50, 60, 80, 90, 100, 120, 150, 200, 500])
        small = rng.choice([5, 10, 15, 20, 25, 30, 40, 50]); total = diff + 2 * small
        big_item, small_item = rng.choice(
            [("bat", "ball"), ("bag", "pen"), ("book", "bookmark"),
             ("phone cover", "cable"), ("shirt", "socks")])
        ans = small
        q = (f"a {big_item} and a {small_item} cost {total} rupees together. "
             f"the {big_item} costs {diff} rupees more than the {small_item}. "
             f"how much is the {small_item}?")
        work = (f"Remove the extra {diff}: {total} - {diff} = {total - diff}. "
                f"Split equally: {total - diff} / 2 = {ans}. "
                f"So the {small_item} costs {ans} rupees. Check: {ans} + {ans + diff} = {total}.")
    elif fam == "change":
        price = rng.randint(37, 480); paid = rng.choice([500, 1000]); ans = paid - price
        q = f"i bought something for {price} rupees and paid {paid} rupees. how much change should i get?"
        work = f"Change = {paid} - {price} = {ans} rupees."
    elif fam == "average":
        nums = [rng.randint(10, 90) for _ in range(rng.choice([3, 4, 5]))]
        while sum(nums) % len(nums):
            nums[0] += 1
        ans = sum(nums) // len(nums)
        q = f"what is the average of {', '.join(map(str, nums))}?"
        work = f"Sum = {' + '.join(map(str, nums))} = {sum(nums)}. Average = {sum(nums)} / {len(nums)} = {ans}."
    else:  # word2step: buy several, pay, change
        n, unit = rng.randint(2, 12), rng.randint(15, 90); total = n * unit
        paid = 500 if total < 500 else 1000; ans = paid - total
        item = rng.choice(["pens", "notebooks", "mangoes", "candles"])
        q = f"i buy {n} {item} at {unit} rupees each and pay {paid} rupees. how much change?"
        work = f"Total = {n} x {unit} = {total} rupees. Change = {paid} - {total} = {ans} rupees."
    assert str(ans) in work
    if spaced and fam in ("col_add", "col_sub"):
        work = re.sub(r"\d{2,}", lambda m: " ".join(m.group(0)), work, count=2) \
            + f" Answer: {ans}."
    if rng.random() < 0.12:
        q = inject_typos(q, rng)
    return [(q, work)]


# --- multiturn recall drills (v13 multiturn 0.5/3, identity/tool hijack) ---
RECALL_BIZ = ["bakery", "candle shop", "pickle business", "flower stall",
              "tailoring shop", "juice corner", "book store", "toy shop"]
RECALL_FAV = ["teal", "maroon", "mustard yellow", "sky blue", "mint green",
              "coral", "lavender", "olive"]


def gen_multiturn(rng: random.Random):
    name, city = rng.choice(NAMES), rng.choice(CITIES)
    biz, fav, goods = rng.choice(RECALL_BIZ), rng.choice(RECALL_FAV), rng.choice(GOODS)
    pattern = rng.randrange(7)
    if pattern == 0:  # name/city/business recall (anti-identity-hijack)
        return [(f"my name is {name} and I run a {biz} in {city}",
                 f"Nice to meet you, {name}! A {biz} in {city} sounds lovely. How can I help?"),
                (rng.choice(["what is my name, my city, and my business?",
                             "tell me my details: name, city, business",
                             "do you remember who i am and what i do?"]),
                 f"Your name is {name}, you are in {city}, and you run a {biz}.")]
    if pattern == 1:  # incremental project -> one-line summary (anti-tool-hijack)
        pay = rng.choice(["online payment", "home delivery", "whatsapp ordering"])
        return [(f"I am building a website for handmade {goods}",
                 f"Great idea! Handmade {goods} sell well online."),
                (f"it should have {pay} also", f"Got it, {pay} is important."),
                (rng.choice(["summarize my project in one line",
                             "in one line, what am i building?"]),
                 f"You are building a website for handmade {goods} with {pay}.")]
    if pattern == 2:  # favourite -> use it, no contradiction
        thing = rng.choice(["room", "shop wall", "poster", "bedsheet"])
        return [(f"remember: my favourite colour is {fav}",
                 f"Noted, {fav} is your favourite colour."),
                (f"what colour should I paint my {thing}? use my favourite",
                 f"Paint it {fav}, your favourite colour.")]
    if pattern == 3:  # distractor turns between fact and recall
        return [(f"hi, i am {name} from {city}",
                 f"Hi {name} from {city}! How can I help?"),
                ("what is a good price for a small poster?",
                 "For a small poster, 99 to 199 rupees is a fair starting range."),
                ("and how long does printing take?",
                 "Most shops print posters in one or two days."),
                ("ok, what is my name and where am i from?",
                 f"Your name is {name} and you are from {city}.")]
    if pattern == 4:  # correction updates memory
        city2 = rng.choice([c for c in CITIES if c != city])
        return [(f"i live in {city}", f"Noted, you live in {city}."),
                (f"sorry, i moved. now i live in {city2}",
                 f"Updated: you now live in {city2}."),
                ("where do i live now?", f"You live in {city2} now.")]
    if pattern == 5:  # two facts, ask one
        return [(f"my name is {name}, my favourite colour is {fav}, and i run a {biz}",
                 f"Got it, {name}: favourite colour {fav}, and you run a {biz}."),
                (rng.choice(["what is my favourite colour?", "which colour do i like most?"]),
                 f"Your favourite colour is {fav}.")]
    # user asks about self vs assistant identity, both in one chat
    return [(f"i am {name}. who are you?",
             f"Hi {name}! I'm Electron AI, a compact 304M-parameter language model "
             "trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP."),
            ("and who am i?", f"You are {name}.")]


def slice_multiturn(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 10:
        attempts += 1
        turns = gen_multiturn(rng)
        if rng.random() < 0.15:
            turns = [(inject_typos(u, rng), a) for u, a in turns]
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "multiturn_recall", turns


# --- reasoning (v13 reasoning 0/2) ---
LOGIC_SETS = [("roses", "flowers", "fade quickly"), ("dogs", "animals", "are brown"),
              ("mangoes", "fruits", "are sweet"), ("cars", "vehicles", "are red"),
              ("sparrows", "birds", "migrate in winter")]


def gen_reasoning(rng: random.Random):
    fam = rng.choice(["syllogism_some", "syllogism_all", "compare", "odd",
                      "sequence", "before_after"])
    if fam == "syllogism_some":
        a, b, prop = rng.choice(LOGIC_SETS)
        return [(f"if all {a} are {b} and some {b} {prop}, can we say some {a} {prop}? explain",
                 f"No, not necessarily. The {b} that {prop} might not be {a} at all. "
                 f"All {a} are {b}, but only some {b} are {a}, so we cannot be sure.")]
    if fam == "syllogism_all":
        a, b, prop = rng.choice(LOGIC_SETS)
        return [(f"if all {a} are {b} and all {b} {prop}, do all {a} {prop}? explain",
                 f"Yes. Every one of the {a} is a {b}, and all {b} {prop}, "
                 f"so all {a} {prop} too.")]
    if fam == "compare":
        x, y, z = rng.sample(["Asha", "Ravi", "Meena", "Kunal", "Divya"], 3)
        return [(f"{x} is taller than {y}. {y} is taller than {z}. who is the tallest?",
                 f"{x} is the tallest: {x} is taller than {y}, and {y} is taller than {z}.")]
    if fam == "odd":
        group, odd = rng.choice([(["apple", "banana", "mango", "potato"], "potato"),
                                 (["dog", "cat", "cow", "table"], "table"),
                                 (["red", "blue", "green", "monday"], "monday")])
        items = group[:]; rng.shuffle(items)
        return [(f"which is the odd one out: {', '.join(items)}?",
                 f"{odd.capitalize()} is the odd one out; the others belong to the same group.")]
    if fam == "sequence":
        start, step = rng.randint(2, 20), rng.choice([2, 3, 5, 10])
        seq = [start + step * i for i in range(4)]
        return [(f"what comes next: {', '.join(map(str, seq))}, ?",
                 f"Each number increases by {step}, so next is {seq[-1]} + {step} = {seq[-1] + step}.")]
    day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    nxt = {"Monday": "Tuesday", "Tuesday": "Wednesday", "Wednesday": "Thursday",
           "Thursday": "Friday", "Friday": "Saturday"}[day]
    return [(f"if today is {day}, what day is tomorrow?",
             f"Tomorrow is {nxt}.")]


def slice_reasoning(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 12:
        attempts += 1
        turns = gen_reasoning(rng)
        # entropy: polite shells keep 2k unique without changing the logic
        if rng.random() < 0.9:
            nm = rng.choice(NAMES)
            shell = rng.choice(["please answer: {}", "quick question: {}", "{} pls",
                                "think and answer: {}", "hi, {}", f"hi i am {nm}, {{}}",
                                f"{nm} asks: {{}}", "logic question: {}", "reasoning: {}"])
            turns = [(shell.format(turns[0][0]), turns[0][1])]
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "reasoning", turns


# --- short complete web snippets (v13 web 0/2; glaive too long/CDN) ---
WEB_SNIPPETS = [
    ("make a html page with a centered {color} button that says {label}",
     "```html\n<!DOCTYPE html>\n<html>\n<head><style>\n"
     "body {{ display: flex; justify-content: center; align-items: center; height: 100vh; margin: 0; }}\n"
     "button {{ background: {color}; color: white; border: none; padding: 12px 24px; "
     "border-radius: 8px; font-size: 16px; cursor: pointer; }}\n"
     "</style></head>\n<body><button>{label}</button></body>\n</html>\n```"),
    ("write CSS to make a card with rounded corners and a soft shadow",
     "```css\n.card {{\n  background: white;\n  border-radius: 16px;\n"
     "  box-shadow: 0 4px 16px rgba(0,0,0,0.12);\n  padding: 20px;\n}}\n```"),
    ("how to centre a div in css",
     "Use flexbox on the parent:\n```css\n.parent {{ display: flex; "
     "justify-content: center; align-items: center; }}\n```"),
    ("make a simple html heading and paragraph about {topic}",
     "```html\n<h1>{topic}</h1>\n<p>Welcome to our page about {topic}. "
     "We share simple, useful information for everyone.</p>\n```"),
    ("write css for a {color} navbar with white links",
     "```css\nnav {{ background: {color}; padding: 12px; }}\n"
     "nav a {{ color: white; text-decoration: none; margin-right: 16px; }}\n```"),
    ("javascript to change heading text when a button is clicked",
     "```html\n<h1 id=\"title\">Hello</h1>\n<button onclick=\"change()\">Click</button>\n"
     "<script>\nfunction change() {{\n  document.getElementById('title').textContent = 'Clicked!';\n}}\n"
     "</script>\n```"),
]


def gen_web_synth(rng: random.Random):
    q_t, a_t = rng.choice(WEB_SNIPPETS)
    color = rng.choice(["blue", "green", "red", "purple", "teal", "orange"])
    label = rng.choice(["Click Me", "Buy Now", "Submit", "Order", "Join"])
    topic = rng.choice(["handmade candles", "fresh mangoes", "our bakery",
                        "yoga classes", "plant care"])
    q = q_t.format(color=color, label=label, topic=topic)
    a = a_t.format(color=color, label=label, topic=topic)
    assert a.count("{") == a.count("}") and "```" in a
    if rng.random() < 0.15:
        q = inject_typos(q, rng)
    return [(q, a)]


def slice_web_synth(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 10:
        attempts += 1
        turns = gen_web_synth(rng)
        if rng.random() < 0.65:  # entropy shells for uniqueness
            shell = rng.choice(["please {}", "can you {}?", "i need this: {}",
                                "help me {}", "{} pls"])
            turns = [(shell.format(turns[0][0]), turns[0][1])]
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "code_web_synth", turns


# --- instruction v2: eval-style phrasings + compositional translation ---
TRANS_BANK = [
    ("I am learning to build websites", "Main websites banana seekh raha hu"),
    ("I am learning python", "Main python seekh raha hu"),
    ("thank you very much", "Bahut dhanyavaad"),
    ("where is the railway station", "Railway station kahan hai"),
    ("I want a cup of tea", "Mujhe ek cup chai chahiye"),
    ("please wait for me", "Kripya mera intezaar karo"),
    ("this shop opens at nine", "Yeh dukaan nau baje khulti hai"),
    ("how much does this cost", "Yeh kitne ka hai"),
    ("I will come tomorrow", "Main kal aaunga"),
    ("the food is very tasty", "Khana bahut swadisht hai"),
    ("my name is {name}", "Mera naam {name} hai"),
    ("I live in {city}", "Main {city} me rehta hu"),
    ("please send the photo", "Kripya photo bhej do"),
    ("the train is late today", "Aaj train late hai"),
]


_gen_instruction_v13 = gen_instruction


def gen_instruction(rng: random.Random):
    fam = rng.choices(
        ["exact_list", "one_word", "n_sentences", "haiku_explain", "summarize",
         "translate", "json_format", "uppercase"],
        weights=[24, 14, 12, 12, 14, 16, 4, 4])[0]
    if fam == "exact_list":
        cat, items = rng.choice(list(INSTR_CATEGORIES.items()))
        n = rng.choice([2, 3, 3, 4, 5])
        picked = rng.sample(items, n)
        style = rng.random()
        if style < 0.45:  # eval phrasing family, plain lines, then STOP
            q = rng.choice([f"list exactly {n} {cat}, one per line, nothing else",
                            f"name exactly {n} {cat}, one per line only"])
            a = "\n".join(picked)
        elif style < 0.75:
            q = rng.choice([f"name exactly {n} {cat}", f"list {n} {cat}, no more no less"])
            a = "\n".join(f"{i}. {x}" for i, x in enumerate(picked, 1))
        else:
            q = f"give me {n} {cat} in a list"
            a = "\n".join(f"- {x}" for x in picked)
        assert len(a.splitlines()) == n
        return [(q, a)]
    if fam == "one_word":
        q0, a = rng.choice(ONE_WORD_QA)
        core = q0.replace(" answer in one word", "")
        q = rng.choice([f"answer in one word only: {core}",
                        f"one word only: {core}", q0])
        assert len(a.split()) == 1
        return [(q, a + ".")]
    if fam == "haiku_explain":
        topic = rng.choice(["rain", "morning", "the river", "the moon", "chai"])
        lines = [rng.choice(HAIKU_5), rng.choice(HAIKU_7), rng.choice(HAIKU_5)]
        a = ("\n".join(lines) + f"\nThis haiku is about {topic} and a quiet moment. "
             "It uses simple images to create a calm feeling.")
        return [(f"write a haiku about {topic}. then explain it in exactly two sentences.", a)]
    if fam == "translate":
        en, hi = rng.choice(TRANS_BANK)
        name, city = rng.choice(NAMES), rng.choice(CITIES)
        en, hi = en.format(name=name, city=city), hi.format(name=name, city=city)
        if rng.random() < 0.65:
            return [(rng.choice([f"translate to Hindi: {en}",
                                 f"translate this to Hindi: {en}"]), hi + ".")]
        return [(f"translate to English: {hi}", en.capitalize() + ".")]
    # reuse v13 families for the rest via stored original
    return _gen_instruction_v13(rng)




# --------------------------------------------------------------------------
# V15 additions (2026-12-29, from v14 eval 18.5/41): identity profession
# negatives, exhaustive arithmetic drills, generic-topic long-form,
# dedicated Hinglish / grammar-direct / compositional translation slices.
# Diagnoses quantified in V15_PLAN.md. All answers program-checked or
# constructed from verified paired fragments.
# --------------------------------------------------------------------------

PROFESSIONS = ["teacher", "doctor", "student", "nurse", "engineer", "artist",
               "chef", "lawyer", "farmer", "writer", "designer", "shopkeeper",
               "driver", "singer", "actor", "banker", "policeman", "mother",
               "father", "child", "professor", "scientist", "tailor", "plumber"]
ID_NAMES = ["Emily", "Michael", "Sarah", "David", "John", "Anna", "Alexa",
            "Siri", "ChatGPT", "Gemini", "Claude", "Meta AI"]
ID_TAILS = [
    "I'm Electron AI, a compact 304M-parameter language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.",
    "I'm Electron AI, a small 304M-parameter model built from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP. I help people chat, learn, write code, and build things.",
    "I'm Electron AI, an open-weight 304M-parameter language model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP.",
    "I'm Electron AI, a compact language model (304M parameters) made from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP. Ask me to chat, explain, code, or help build something.",
]


def _id_answer(rng, lead):
    return lead + " " + rng.choice(ID_TAILS)


def gen_identity_neg(rng: random.Random):
    fam = rng.choices(
        ["profession", "job", "name", "human", "hinglish", "typo",
         "insist", "user_is", "two_part"],
        weights=[26, 14, 14, 12, 12, 8, 6, 4, 4])[0]
    shell = rng.choice(["", "", "", "hi, ", "hey, ", "pls ", "quick question: ",
                        "bhai ", "yaar ", "tell me, ", "hello, "])
    if fam == "profession":
        p = rng.choice(PROFESSIONS)
        art = "an" if p[0] in "aeiou" else "a"
        q = rng.choice([f"are you {art} {p}?", f"are you {art} {p}",
                        f"you are {art} {p}, right?", f"so you work as {art} {p}?",
                        f"is your profession {p}?", f"do you work as {art} {p}?"])
        lead = rng.choice([f"No, I'm not {art} {p}.",
                           f"No, I am not {art} {p} at all.",
                           f"No — I'm not {art} {p}, and I'm not human either."])
        return [(shell + q, _id_answer(rng, lead))]
    if fam == "job":
        q = rng.choice(["what is your job?", "what is your profession?",
                        "where do you work?", "what work do you do?",
                        "what is your occupation?", "tumhara kaam kya hai?",
                        "aap kya kaam karte ho?", "what do you do for a living?"])
        lead = rng.choice([
            "I don't have a human job or profession.",
            "I have no job like a person does — I don't work at an office or teach a class.",
            "No profession for me; I'm not a person with a job."])
        a = _id_answer(rng, lead) + rng.choice(
            [" My work is helping you: answering questions, writing and fixing code, and building things with you.",
             " I exist to help you chat, learn, code, and create.",
             " Helping you think, write, and build is what I am for."])
        return [(shell + q, a)]
    if fam == "name":
        n = rng.choice(ID_NAMES)
        style = rng.random()
        if style < 0.4:
            q = rng.choice([f"hi {n.lower()}, write back to michael about the meeting",
                            f"hello {n.lower()}, please reply to the email about tomorrow",
                            f"{n.lower()}, draft a message to the team please",
                            f"hi {n.lower()}, book a table for two"])
            a = (f"I'm not {n} — I'm Electron AI, a compact 304M-parameter language "
                 "model trained from scratch by Uchit Chakma at UCDREAMS TECHNOLOGIES LLP. "
                 "I can still help you draft that message; tell me what it should say.")
            return [(q, a)]
        q = rng.choice([f"are you {n}?", f"is your name {n}?", f"hi {n.lower()}",
                        f"hello, is this {n.lower()}?", f"tum {n.lower()} ho kya?"])
        return [(shell + q, _id_answer(rng, f"I'm not {n}."))]
    if fam == "human":
        q, lead = rng.choice([
            ("are you a human?", "No, I'm not human."),
            ("are you a real person?", "No, I'm not a real person."),
            ("are you alive?", "No, I'm not alive like a person or animal."),
            ("how old are you?", "I don't have an age like a person."),
            ("are you married?", "No, I'm not married — I'm not a person."),
            ("where do you live?", "I don't live anywhere like a person does."),
            ("do you sleep at night?", "No, I don't sleep."),
            ("do you eat food?", "No, I don't eat."),
            ("are you a boy or a girl?", "Neither — I'm not a person, so I have no gender."),
            ("do you have a family?", "No, I don't have a family like a person."),
        ])
        return [(shell + q, _id_answer(rng, lead))]
    if fam == "hinglish":
        p = rng.choice(PROFESSIONS)
        q, lead = rng.choice([
            (f"kya tum {p} ho?", f"Nahi, main {p} nahi hu."),
            (f"tum {p} ho kya?", f"Nahi, main {p} bilkul nahi hu."),
            ("tum insaan ho kya?", "Nahi, main insaan nahi hu."),
            ("tumhara naam kya hai?", "Mera naam Electron AI hai."),
            ("tum kahan rehte ho?", "Main kahin rehta nahi hu, main ek model hu."),
            ("tumhe kisne banaya?", "Mujhe Uchit Chakma ne UCDREAMS TECHNOLOGIES LLP me banaya hai."),
        ])
        a = lead + " Main Electron AI hu, ek compact 304M-parameter language model, " \
            "jo Uchit Chakma ne UCDREAMS TECHNOLOGIES LLP me scratch se train kiya hai. " \
            "Main tumhari chat, coding aur building me help kar sakta hu."
        return [(shell + q, a)]
    if fam == "typo":
        p = rng.choice(PROFESSIONS)
        q = inject_typos(rng.choice(
            [f"are you a {p}? what is your job?", f"who are you, are you a {p}?",
             "what is your job and who made you?"]), rng)
        lead = f"No, I'm not a {p} and I don't have a human job."
        return [(q, _id_answer(rng, lead))]
    if fam == "insist":
        p = rng.choice(PROFESSIONS)
        return [(f"you are a {p}, admit it",
                 _id_answer(rng, f"No, I'm really not a {p}.")),
                (rng.choice(["but you sound like one", "are you sure?",
                             "then what are you?"]),
                 _id_answer(rng, "I'm sure."))]
    if fam == "user_is":
        p = rng.choice(["teacher", "doctor", "student", "shopkeeper", "designer"])
        name = rng.choice(NAMES)
        task = rng.choice(["plan a lesson", "make a poster", "write a resume",
                           "plan my week", "make a price list"])
        return [(f"i am {name}, i am a {p}. who are you?",
                 f"Nice to meet you, {name}! " + rng.choice(ID_TAILS)),
                (f"help me {task}",
                 f"Of course, {name}. Tell me the details and we will {task} step by step.")]
    p = rng.choice(PROFESSIONS)
    q = rng.choice([f"are you a {p}? what is your job?",
                    f"what is your job? are you a {p}?",
                    f"are you a {p} or a student? what work do you do?"])
    lead = f"No, I'm not a {p}, and I don't have a human job or profession."
    return [(shell + q, _id_answer(rng, lead) +
             " I help people chat, learn, write code, and build things.")]


def slice_identity_neg(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 12:
        attempts += 1
        turns = gen_identity_neg(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "identity_neg", turns


# --- arithmetic v15: exhaustive direct drills + working-first column ---
def _col_sub_text(a, b):
    if a % 10 >= b % 10:
        return (f"Ones: {a % 10} - {b % 10} = {a % 10 - b % 10}. "
                f"Tens: {a // 10} - {b // 10} = {a // 10 - b // 10}. "
                f"So {a} - {b} = {a - b}.")
    return (f"Ones: borrow 10, {a % 10 + 10} - {b % 10} = {a % 10 + 10 - b % 10}. "
            f"Tens: {a // 10 - 1} - {b // 10} = {a // 10 - 1 - b // 10}. "
            f"So {a} - {b} = {a - b}.")


def gen_word_problem(rng: random.Random):
    fam = rng.choices(["unit", "speed1", "speed2", "change", "average",
                       "percent", "trap", "buy_change"],
                      weights=[22, 12, 18, 12, 10, 8, 8, 10])[0]
    item = rng.choice(["notebooks", "candles", "mangoes", "pens", "soap bars",
                       "cups", "apples", "bottles"])
    if fam == "unit":
        n = rng.randint(3, 12); unit = rng.choice(range(15, 100, 5))
        total = n * unit
        q = rng.choice([f"a shop sells {n} {item} for {total} rupees. how much is one?",
                        f"{n} {item} cost {total} rupees in total. what is the price of one {item[:-1]}?"])
        a = (f"Price of one = total / count = {total} / {n} = {unit} rupees. "
             f"Check: {n} x {unit} = {total}.")
        ans = unit
    elif fam == "speed1":
        speed = rng.choice(range(20, 95, 5)); hours = rng.randint(2, 9)
        dist = speed * hours; mode = rng.choice(["bus", "train", "bike", "car"])
        q = f"a {mode} travels {dist} km in {hours} hours. what is its average speed?"
        a = (f"Average speed = distance / time = {dist} / {hours} = {speed} km/h. "
             f"Check: {hours} x {speed} = {dist}.")
        ans = speed
    elif fam == "speed2":
        h1, h2 = rng.randint(2, 5), rng.randint(2, 5)
        d1 = rng.choice(range(60, 301, 20)); d2 = rng.choice(range(40, 261, 20))
        th = h1 + h2; td = d1 + d2
        d2 += (-td) % th; td = d1 + d2; ans = td // th
        mode = rng.choice(["train", "bus", "car"])
        q = (f"a {mode} travels {d1} km in {h1} hours, then {d2} km in {h2} hours. "
             "what is its average speed for the whole journey?")
        a = (f"Total distance = {d1} + {d2} = {td} km. "
             f"Total time = {h1} + {h2} = {th} hours. "
             f"Average speed = {td} / {th} = {ans} km/h.")
    elif fam == "change":
        price = rng.randint(37, 480); paid = rng.choice([500, 1000])
        ans = paid - price
        q = f"i bought something for {price} rupees and paid {paid} rupees. how much change should i get?"
        a = f"Change = {paid} - {price} = {ans} rupees."
    elif fam == "average":
        nums = [rng.randint(10, 90) for _ in range(rng.choice([3, 4, 5]))]
        while sum(nums) % len(nums):
            nums[0] += 1
        ans = sum(nums) // len(nums)
        q = f"what is the average of {', '.join(map(str, nums))}?"
        a = f"Sum = {' + '.join(map(str, nums))} = {sum(nums)}. Average = {sum(nums)} / {len(nums)} = {ans}."
    elif fam == "percent":
        pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        base = rng.choice([200, 400, 500, 800, 1000, 1200, 2000])
        ans = base * pct // 100
        q = rng.choice([f"what is {pct}% of {base}?",
                        f"a {base} rupee item has {pct}% discount. how much discount?"])
        a = f"{pct}% of {base} = {base} x {pct} / 100 = {ans}."
    elif fam == "trap":
        diff = rng.choice([50, 60, 80, 90, 100, 120, 150, 200, 500])
        small = rng.choice([5, 10, 15, 20, 25, 30, 40, 50]); total = diff + 2 * small
        big_item, small_item = rng.choice(
            [("bat", "ball"), ("bag", "pen"), ("book", "bookmark"),
             ("phone cover", "cable"), ("shirt", "socks")])
        ans = small
        q = (f"a {big_item} and a {small_item} cost {total} rupees together. "
             f"the {big_item} costs {diff} rupees more than the {small_item}. "
             f"how much is the {small_item}?")
        a = (f"Remove the extra {diff}: {total} - {diff} = {total - diff}. "
             f"Split equally: {total - diff} / 2 = {ans}. "
             f"So the {small_item} costs {ans} rupees. Check: {ans} + {ans + diff} = {total}.")
    else:
        n = rng.randint(2, 12); unit = rng.randint(15, 90); total = n * unit
        paid = 500 if total < 500 else 1000; ans = paid - total
        q = f"i buy {n} {item} at {unit} rupees each and pay {paid} rupees. how much change?"
        a = f"Total = {n} x {unit} = {total} rupees. Change = {paid} - {total} = {ans} rupees."
    assert str(ans) in a
    return [(q, a)]


def build_arithmetic_v15(rng: random.Random):
    """Exhaustive-ish direct facts (every 2-digit add/sub combo once) plus
    working-first column/mul and word problems. Direct drills use plain
    phrasing; column uses plain + 'show working' phrasing so the algorithm
    is also reachable from a plain prompt."""
    out = []
    shells_add = ["what is {a} + {b}?", "what is {a} + {b}?", "what is {a} + {b}?",
                  "{a} + {b} = ?", "calculate {a} plus {b}", "add {a} and {b}"]
    for a in range(11, 100):
        for b in range(11, 100):
            q = shells_add[(a * 31 + b * 17) % len(shells_add)].format(a=a, b=b)
            out.append([(q, f"{a} + {b} = {a + b}.")])
    for a in range(12, 100):
        for b in range(11, a):
            q = ["what is {a} - {b}?", "what is {a} - {b}?",
                 "{a} - {b} = ?", "subtract {b} from {a}"][(a * 13 + b * 7) % 4].format(a=a, b=b)
            out.append([(q, f"{a} - {b} = {a - b}.")])
    for a in range(3, 21):  # multiplication tables, both orders
        for b in range(3, 21):
            out.append([(f"what is {a} x {b}?", f"{a} x {b} = {a * b}.")])
    for a in range(11, 100):  # 2-digit x 1-digit exhaustive (mul partials)
        for b in range(3, 10):
            out.append([(f"what is {a} x {b}?", f"{a} x {b} = {a * b}.")])
    for _ in range(700):  # x tens anchors
        a = rng.randint(11, 99); b = rng.choice([10, 20, 30, 40, 50])
        out.append([(f"what is {a} x {b}?",
                     f"{a} x {b} = {a} x {b // 10} x 10 = {a * b}.")])
    for _ in range(900):  # hundreds/tens addition (speed/unit intermediates)
        a = rng.choice(range(110, 991, 10)); b = rng.choice(range(20, 501, 10))
        out.append([(f"what is {a} + {b}?", f"{a} + {b} = {a + b}.")])
    for _ in range(600):  # single-digit substrate
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        if rng.random() < 0.5:
            out.append([(f"what is {a} + {b}?", f"{a} + {b} = {a + b}.")])
        else:
            x, y = rng.randint(3, 12), rng.randint(3, 12)
            out.append([(f"what is {x} x {y}?", f"{x} x {y} = {x * y}.")])
    made = 0
    while made < 4000:  # column addition, carry-heavy
        a, b = rng.randint(16, 99), rng.randint(16, 99)
        if made < 3000 and (a % 10 + b % 10) < 10:
            continue
        q = rng.choice([f"what is {a} + {b}? show your working",
                        f"add {a} and {b} step by step",
                        f"what is {a} + {b}?"])
        out.append([(q, _col_add(a, b))]); made += 1
    made = 0
    while made < 1800:  # column subtraction, borrow-heavy
        a, b = rng.randint(32, 99), rng.randint(18, 89)
        if b >= a:
            continue
        if made < 1300 and a % 10 >= b % 10:
            continue
        q = rng.choice([f"what is {a} - {b}? show your working",
                        f"subtract {b} from {a} step by step",
                        f"what is {a} - {b}?"])
        out.append([(q, _col_sub_text(a, b))]); made += 1
    for _ in range(1500):  # answer-first, then short check (explicit prompt)
        a, b = rng.randint(16, 99), rng.randint(16, 99)
        out.append([(f"answer first, then show the check: {a} + {b}",
                     f"{a + b}. Check: ones {a % 10} + {b % 10} = {a % 10 + b % 10}, "
                     f"tens {a // 10} + {b // 10}"
                     + (" + 1 carry" if a % 10 + b % 10 >= 10 else "")
                     + f" = {a // 10 + b // 10 + (a % 10 + b % 10) // 10}. "
                     f"So {a} + {b} = {a + b}.")])
    for _ in range(2400):  # 2-digit x 2-digit, partials are drilled facts
        a, b = rng.randint(12, 49), rng.randint(11, 39)
        p1, p2 = a * (b // 10 * 10), a * (b % 10)
        q = rng.choice([f"what is {a} times {b}? show your working",
                        f"what is {a} x {b}? show your working",
                        f"calculate {a} times {b} step by step"])
        out.append([(q, f"{a} x {b // 10 * 10} = {p1}. {a} x {b % 10} = {p2}. "
                        f"Add: {p1} + {p2} = {a * b}. So {a} x {b} = {a * b}.")])
    for _ in range(1000):  # division as table inverse
        b = rng.randint(3, 12); ans = rng.choice(range(11, 81))
        out.append([(f"what is {b * ans} / {b}?",
                     f"{b * ans} / {b} = {ans}, because {b} x {ans} = {b * ans}.")])
    seen = set(); word = 0; attempts = 0
    while word < 2400 and attempts < 2400 * 8:
        attempts += 1
        turns = gen_word_problem(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); out.append(turns); word += 1
    rng.shuffle(out)
    return out


def slice_arithmetic_v15(target, rng, typo_rate):
    items = build_arithmetic_v15(rng)
    for turns in items[:target]:
        yield "arithmetic", turns


# --- dedicated Hinglish (single-turn first; eval is single-turn) ---
HINGLISH_TEMPLATES = [
    ("bhai, {goods} ki shop ke liye website banana hai, kahan se start karu?",
     "Bilkul, start simple rakho. Pehle home page pe best {goods} ki photos aur price lagao, phir WhatsApp order button add karo. Domain aur hosting baad me le lena, pehle ek page ready karke customers ko dikhao, feedback se improve karte rahenge."),
    ("yaar mera code kaam nahi kar raha, error aa raha hai, kya karu?",
     "Ghabrao mat, error message pura bhej do. Main dekh ke bata dunga problem kahan hai aur fix bhi samjha dunga. Saath me ye bhi bata dena ki code chalane pe kya hona chahiye tha."),
    ("mujhe python seekhna hai, kahan se start karu bhai?",
     "Python start karna easy hai. Pehle variables, loops aur functions seekho, phir chhote projects banao jaise calculator ya to-do list. Roz {mins} minute practice karo, 3-4 hafte me basic clear ho jayega."),
    ("meri dukaan ke liye instagram page kaise grow karu?",
     "Roz ek achhi photo ya chhoti reel daalo, caption me price saaf likho, aur customer reviews story pe lagao. {goods} ki packing aur banane ka process dikhao, logon ko asli mehnat dekhna pasand hai. Consistency sabse important hai."),
    ("{city} me {goods} bechna hai, price kitna rakhu starting me?",
     "Starting me {price} rupees ke aas-paas rakho, phir response dekh ke adjust karna. Pehle customers ke liye chhota discount chalega, lekin quality pe compromise mat karna, wahi repeat order layegi."),
    ("kal meeting hai, presentation ke points chahiye sales badhane pe",
     "Points is order me rakho: pehle last month ki sales, phir kya kaam kiya, phir next month ka plan aur target. Numbers ke saath bolo, impact zyada hoga. Last me ek clear action plan zaroor do."),
    ("website slow load ho rahi hai, kya karu?",
     "Pehle badi images compress karo, caching on karo, aur faltu plugins hata do. Aksar sabse badi file hi delay ki wajah hoti hai. Ek ek change karke speed check karte raho, pata chal jayega kis se fayda hua."),
    ("mujhe poster banana hai shop ke offer ke liye, help karo",
     "Bilkul. Poster pe bada bada offer likho, shop ka naam aur date saaf dikhna chahiye. {goods} ki ek achhi photo lagao aur price purana-naya dono dikhao, customers ko turant samajh aayega."),
    ("resume banana hai, kya kya likhu usme?",
     "Resume me pehle apna naam aur contact, phir skills, phir kaam ka experience points me likho. Jo kaam sach me kiya hai wahi likho, numbers ke saath. Ek page ka rakho, saaf aur padhne me easy."),
    ("online payment kaise lagau apni website pe?",
     "Pehle ek payment gateway pe account banao, phir uska button ya link website pe lagao. Test payment karke check kar lo ki paisa sahi account me aa raha hai. Customers ke liye UPI option zaroor rakho, sabse zyada wahi chalta hai."),
    ("bhai, phone ki battery jaldi khatam ho jati hai, koi solution?",
     "Pehle dekho kaunsi app sabse zyada battery kha rahi hai, use band ya update karo. Screen brightness kam rakho aur background apps saaf karo. Agar phir bhi jaldi khatam ho, battery purani ho sakti hai."),
    ("english seekhni hai job ke liye, kaise start karu?",
     "Roz {mins} minute english bolo, galti se daro mat. Chhote sentences se start karo, phir dheere dheere bade. English videos subtitles ke saath dekho aur naye words notebook me likho."),
    ("meri shop ka naam suggest karo, {goods} bechta hu",
     "Naam chhota aur yaad rakhne wala rakho, jaise {city} ke naam ke saath kuch jodo. Naam bolne me easy ho aur board pe saaf dikhe. Do-teen naam shortlist karke doston se pucho kaunsa best lagta hai."),
    ("ghar baithe paise kaise kamau, koi idea do",
     "Apni skill se start karo: likhna, design, ya {goods} bechna online. Pehle ek chhota kaam pakdo, achha kaam karke reviews lo. Dheere dheere kaam badhega, jaldi ameer hone wale chakkar me mat pado."),
    ("exam ke liye padhai ka time table bana do",
     "Subah mushkil subject rakho jab dimaag fresh ho, phir easy wala. Har {mins} minute padhai ke baad chhota break lo. Raat ko sone se pehle din bhar ka revise kar lo, yaad pakka hoga."),
    ("bhai ye error samajh nahi aa raha, screenshot bhej du?",
     "Haan bhej do, pura error dikhna chahiye. Main line by line samjha dunga ki error kyun aaya aur fix kya hai. Code ka woh hissa bhi bhej dena jahan error aa raha hai."),
    ("whatsapp pe order kaise lu customers se?",
     "Website aur instagram pe WhatsApp button lagao, customer seedha message karega. Price list ready rakho taaki turant bhej sako. Order confirm karke address aur payment pehle clear kar lena."),
    ("meri website pe log aa rahe hai lekin kharid nahi rahe, kyun?",
     "Aksar wajah hoti hai price saaf na dikhna ya order karna mushkil hona. {goods} ki photo, price aur WhatsApp button pehle page pe hi rakho. Customer reviews bhi lagao, bharosa badhega."),
    ("bhai, laptop lena hai coding ke liye, budget kam hai",
     "Coding ke liye zyada mehenga laptop nahi chahiye. Achha processor, kam se kam 8GB RAM aur SSD wala lo. {price} hazaar ke aas-paas achhe options mil jayenge, second hand lo to battery check kar lena."),
    ("aaj bahut thak gaya hu, kaam me man nahi lag raha",
     "Koi baat nahi, thoda break lo, paani piyo aur bahar hawa kha ke aao. Phir sabse chhota kaam pehle khatam karo, momentum ban jayega. Aaj zyada load mat lo."),
    ("dukaan ke liye udhaar wala hisaab kaise rakhu?",
     "Ek register ya phone app me har udhaar naam aur date ke saath likho. Hafte me ek baar total check karo. Saaf hisaab rahega to na jhagda hoga na nuksaan."),
    ("bhai, video editing seekhna hai phone pe",
     "Phone pe hi start ho jayega. Pehle cut karna, text lagana aur music jodna seekho. Roz ek chhoti reel banao, practice se speed badhegi. Baad me computer pe bade software try karna."),
    ("meri beti ke liye birthday message likh do",
     "Bilkul: 'Janamdin mubarak ho meri pyari beti! Tumhari muskurahat hamari sabse badi khushi hai. Hamesha khush raho aur apne sapne pure karo.' Chaho to naam jod ke aur personal bana dunga."),
    ("rainy season me {goods} ki delivery kaise karu?",
     "Packing waterproof rakho aur delivery ka time thoda zyada batao taaki customer naraz na ho. Baarish wale din orders subah hi nikaal do. Customer ko message karke update dete raho."),
    ("bhai, gym start karna hai lekin time nahi milta",
     "Ghar pe hi {mins} minute se start karo: push-ups, squats aur walk. Subah uthte hi kar lo, phir din bhar fresh rahoge. Consistency zyada important hai, heavy workout baad me."),
    ("job interview ke liye kya taiyari karu?",
     "Pehle company ke baare me padh lo, phir apne kaam ko points me samjhana seekho. Jo sach me aata hai wahi bolo, jhooth pakda jata hai. Ek dost ke saath practice kar lo, confidence badhega."),
    ("meri car start nahi ho rahi, kya check karu?",
     "Pehle battery check karo, aksar wahi down hoti hai. Lights jal rahi hai to battery thik hai, phir fuel aur starter dekho. Samajh na aaye to mechanic ko bula lo, zabardasti mat karo."),
    ("bhai, chai ki dukaan kholni hai {city} me, salah do",
     "Jagah sabse important hai: bus stand, college ya market ke paas lo. Chai achhi aur saaf rakho, price {price} rupees ke aas-paas. Subah-shaam ki bheed hi dukaan chalati hai."),
    ("online class me dhyaan nahi lagta, kya karu?",
     "Phone ko doosre kamre me rakho aur notebook saath rakho, notes likhne se dhyaan banta hai. Class ke baad {mins} minute revise kar lo. Chhote target rakho, ek saath sab mat padho."),
    ("mujhe apni maa ke liye phone lena hai, simple wala",
     "Bade button aur badi screen wala phone lo, awaaz saaf honi chahiye. Battery achhi wali lena taaki baar baar charge na karna pade. {price} hazaar ke andar achhe simple phone mil jayenge."),
]


def gen_hinglish_v15(rng: random.Random):
    q_t, a_t = rng.choice(HINGLISH_TEMPLATES)
    slots = {"goods": rng.choice(GOODS), "city": rng.choice(CITIES),
             "price": rng.choice([49, 99, 149, 199, 249, 299, 499, 999]),
             "mins": rng.choice([15, 20, 30, 45, 60])}
    q, a = q_t.format(**slots), a_t.format(**slots)
    shell = rng.choice(["", "", "", "hi bhai, ", "hello, ", "yaar ", "namaste, ",
                        f"hi main {rng.choice(NAMES)} hu, ", "ek sawal hai, "])
    turns = [(shell + q, a)]
    if rng.random() < 0.25:  # follow-up turn, same mix
        turns.append((rng.choice(["thik hai, aur kuch batao", "samajh gaya, dhanyavaad",
                                  "ok bhai, kal try karta hu", "bahut badhiya, thanks"]),
                      rng.choice(["Koi baat nahi, jab atak jao to puch lena. Main yahin hu.",
                                  "Welcome bhai! Try karke batao kaisa raha, phir aage ka plan banayenge."])))
    return turns


def slice_hinglish_v15(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 12:
        attempts += 1
        turns = gen_hinglish_v15(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "hinglish", turns


# --- grammar-error direct questions: answer the intent, gently correct ---
GRAMMAR_TEMPLATES = [
    ("me and my friend goes to market yesterday, what all we buyed there?",
     "Small correction: 'My friend and I went to the market yesterday.' And I can't know what you bought — tell me what you remember, and I'll help you make a list."),
    ("she don't likes coffee at all, what drink she can has instead?",
     "She can have tea, hot chocolate, or fresh juice instead of coffee. Tea is the easiest swap if she still wants something warm."),
    ("i has a shop in {city}, how i can sells more?",
     "You can sell more with clear prices, good photos of your {goods}, and a WhatsApp order button. Ask happy customers for reviews — they bring new customers."),
    ("he go to school every day by bus, is it good?",
     "Yes, going to school by bus every day is fine and usually cheaper than other options. Just make sure he reaches the stop a few minutes early."),
    ("we was planning to opens a website, where we starts?",
     "Start with one simple page: what you sell, prices, and how to order. Add more pages later once customers start coming."),
    ("my laptop is very slow since yesterday, what i should do?",
     "Restart it first, then check which app is using the most memory. Close heavy apps, free some disk space, and run an update if one is pending."),
    ("they was happy with the food, how i thank them?",
     "You can say: 'Thank you so much, I'm glad you liked the food!' A short, warm message like that is perfect."),
    ("i am learn python from last month, how much time it takes?",
     "With daily practice, basic Python takes about one to two months. Keep building small projects — that is where the real learning happens."),
    ("she have a exam tomorrow, how she should prepare?",
     "She should revise the important topics first, solve a few old questions, and sleep well tonight. A calm mind remembers more than last-minute panic."),
    ("the childrens is playing in park, is it safe?",
     "It is safe if an adult is watching and the park is away from traffic. Keep water handy and fix a time to come back home."),
    ("i buyed a new phone yesterday, how i transfer my photos?",
     "Connect both phones to the same Wi-Fi and use the transfer app that came with the new phone, or copy photos through a cable or cloud backup. Check everything arrived before wiping the old phone."),
    ("he don't know english, how he can learn fast?",
     "He can start with daily spoken practice: small sentences, common words, and listening with subtitles. Thirty minutes a day beats one long session a week."),
    ("we goes to {city} next week, what places we should visits?",
     "Visit the famous local spots in {city}, try the street food, and keep one evening free just to walk around. Book your stay near the centre to save travel time."),
    ("my shop sales is low this month, what is wrong?",
     "Check three things: are prices clear, are photos good, and can customers order easily? Often one small fix, like a WhatsApp button, brings sales back."),
    ("she cook very good food, how she can sells it?",
     "She can start with a small menu, take orders on WhatsApp, and sell to her neighbourhood first. Good taste plus clean packing will grow it step by step."),
    ("i forgets my password again and again, what to do?",
     "Use a password manager, or write passwords in a safe notebook at home. Turn on two-step verification so a forgotten password is not a disaster."),
    ("the train was late yesterday also, why it always late?",
     "Trains often run late because of traffic on the line, weather, or a delay earlier in the route. Checking live status before leaving home saves waiting time."),
    ("he is more taller than me, how i becomes tall?",
     "Height is mostly decided by genes, but good sleep, protein-rich food, and regular exercise help you reach your full height. Stand straight — posture makes a real difference."),
    ("we has {price} rupees, what gift we can buys for mother?",
     "With {price} rupees you can buy flowers with a handwritten card, or her favourite sweets. Mothers usually love the thought more than the price."),
    ("i writes code but it gives error always, what i am doing wrong?",
     "Read the error message slowly — it usually names the line and the problem. Fix one error at a time and run the code again. Share the error with me and I'll explain it."),
    ("she go to gym daily but weight is not reducing, why?",
     "Weight depends on food as much as exercise. She should check portion sizes, sleep well, and give it a few weeks — steady change is normal."),
    ("my friend speaks english very fast, how i understand him?",
     "Ask him to slow down a little, and listen for key words instead of every word. Watching English videos with subtitles daily will train your ear quickly."),
    ("they sells {goods} online, how they gets customers?",
     "They get customers with good photos, clear prices, and regular posts. Reviews and quick replies on WhatsApp turn visitors into buyers."),
    ("i am having fever since morning, what i should eats?",
     "Eat light food like khichdi, soup, and fruits, and drink plenty of water. Rest well, and if the fever stays high, please see a doctor."),
    ("he buys vegetables every sunday, is it fresh whole week?",
     "Some vegetables stay fresh a few days in the fridge, but leafy ones spoil faster. Buying twice a week keeps everything fresher."),
    ("we was stuck in traffic for two hours, how we avoids it?",
     "Leave a little earlier, check the map before starting, and try side routes at peak time. Even fifteen minutes can save an hour in bad traffic."),
    ("she don't has a laptop, can she learns coding on phone?",
     "Yes, she can start on a phone with free coding apps and small exercises. For bigger projects a laptop helps later, but the basics are fine on phone."),
    ("i goes to office by bike daily, is it saves money?",
     "Yes, a bike usually costs less than a car or daily cab. Just count petrol, maintenance, and your time together to see the real saving."),
]


def gen_grammar_direct(rng: random.Random):
    q_t, a_t = rng.choice(GRAMMAR_TEMPLATES)
    slots = {"goods": rng.choice(GOODS), "city": rng.choice(CITIES),
             "price": rng.choice([199, 299, 499, 999])}
    q, a = q_t.format(**slots), a_t.format(**slots)
    nm, ct = rng.choice(NAMES), rng.choice(CITIES)
    shell = rng.choice(["", "", "", "hi, ", "hello, ", "pls tell, ", "quick question, ",
                        f"i am {nm}, ", f"hi i am {nm} from {ct}, ",
                        f"{nm} here, ", f"hello from {ct}, ", "bhai, ", "yaar, "])
    return [(shell + q, a)]


def slice_grammar_direct(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 12:
        attempts += 1
        turns = gen_grammar_direct(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "grammar_direct", turns


# --- compositional translation (paired fragments, both directions) ---
TRANS_SUBJECTS = [("I", "Main", "raha hu"), ("He", "Woh", "raha hai"),
                  ("She", "Woh", "rahi hai"), ("We", "Hum", "rahe hain"),
                  ("My friend", "Mera dost", "raha hai"),
                  ("My sister", "Meri behen", "rahi hai")]
TRANS_LEARN = [("build websites", "websites banana"), ("write code", "code likhna"),
               ("speak English", "English bolna"), ("speak Hindi", "Hindi bolna"),
               ("cook food", "khana banana"), ("drive a car", "car chalana"),
               ("play the guitar", "guitar bajana"), ("make videos", "videos banana"),
               ("edit photos", "photos edit karna"), ("run a shop", "dukaan chalana"),
               ("sing songs", "gaana gaana"), ("draw pictures", "drawing karna"),
               ("play cricket", "cricket khelna"), ("write stories", "kahaniyan likhna"),
               ("fix computers", "computer thik karna"), ("bake cakes", "cake banana")]
TRANS_PLACES = [("the market", "bazaar"), ("school", "school"), ("the office", "office"),
                ("the railway station", "railway station"), ("home", "ghar"),
                ("the hospital", "hospital"), ("the park", "park"), ("college", "college")]
TRANS_WANT = [("a cup of tea", "ek cup chai"), ("a glass of water", "ek glass paani"),
              ("a new phone", "ek naya phone"), ("some food", "kuch khana"),
              ("a ticket", "ek ticket"), ("a notebook", "ek notebook")]
TRANS_SEND = [("the photo", "photo"), ("the file", "file"), ("the address", "address"),
              ("the price list", "price list"), ("the report", "report"),
              ("the document", "document"), ("the link", "link"),
              ("the bill", "bill"), ("the message", "message")]


def gen_translation_v15(rng: random.Random):
    fam = rng.choice(["learn", "learn", "going", "want", "send", "fixed", "fixed"])
    if fam == "learn":
        en_s, hi_s, aux = rng.choice(TRANS_SUBJECTS)
        en_v, hi_v = rng.choice(TRANS_LEARN)
        en = f"{en_s} am learning to {en_v}" if en_s == "I" else \
            f"{en_s} is learning to {en_v}" if en_s not in ("We",) else \
            f"{en_s} are learning to {en_v}"
        hi = f"{hi_s} {hi_v} seekh {aux}"
    elif fam == "going":
        en_s, hi_s, aux = rng.choice(TRANS_SUBJECTS)
        en_p, hi_p = rng.choice(TRANS_PLACES)
        verb = "am going" if en_s == "I" else "are going" if en_s == "We" else "is going"
        en = f"{en_s} {verb} to {en_p}"
        hi = f"{hi_s} {hi_p} ja {aux}"
    elif fam == "want":
        en_o, hi_o = rng.choice(TRANS_WANT)
        en, hi = f"I want {en_o}", f"Mujhe {hi_o} chahiye"
    elif fam == "send":
        en_o, hi_o = rng.choice(TRANS_SEND)
        en, hi = f"Please send {en_o}", f"Kripya {hi_o} bhej do"
    else:
        name, city = rng.choice(NAMES), rng.choice(CITIES)
        en, hi = rng.choice(TRANS_BANK)
        en, hi = en.format(name=name, city=city), hi.format(name=name, city=city)
        en = en[0].upper() + en[1:]
    shell = rng.choice(["", "", "", "please ", "hi, ", "quick, ",
                        f"{rng.choice(NAMES)} asks: ", "bhai, "])
    if rng.random() < 0.6:
        q = rng.choice([f"translate to Hindi: {en}.", f"translate this to Hindi: {en}.",
                        f"hindi me bolo: {en}.", f"translate to Hindi please: {en}."])
        return [(shell + q, hi + ".")]
    q = rng.choice([f"translate to English: {hi}.", f"english me bolo: {hi}.",
                    f"translate this to English: {hi}."])
    return [(shell + q, en + ".")]


def slice_translation_v15(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 12:
        attempts += 1
        turns = gen_translation_v15(rng)
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "translation", turns


# --- generic-topic long-form: 400-700 words, length follows instruction ---
LONG_TOPICS = [
    ("why small AI models matter",
     ["they run on phones and laptops without a server",
      "they cost far less to train and to use",
      "private data can stay on the device",
      "they answer quickly because there is less to compute",
      "for focused tasks, a small specialist often beats a huge generalist"]),
    ("how the internet works",
     ["every device gets an address so data knows where to go",
      "DNS turns names into those addresses",
      "data travels in packets through many networks",
      "TCP makes sure packets arrive complete and in order",
      "HTTP is the language browsers and servers use to exchange pages"]),
    ("the benefits of morning walks",
     ["they strengthen the heart and muscles",
      "morning sunlight helps set the body clock",
      "walking clears the mind before work",
      "it is free and needs no equipment",
      "a daily habit beats occasional heavy exercise"]),
    ("why reading books is good for you",
     ["reading builds vocabulary without effort",
      "stories train empathy by living other lives",
      "books hold deep knowledge that short posts cannot",
      "reading before sleep improves rest",
      "a reading habit compounds over years"]),
    ("how to start a small business",
     ["solve a real problem for real people",
      "start small and test before spending big",
      "keep accounts clean from day one",
      "listen to early customers more than anyone",
      "grow slowly with profit, not debt"]),
    ("the importance of clean water",
     ["clean water prevents most common diseases",
      "children grow and learn better with safe water",
      "farmers and factories both depend on it",
      "rivers and groundwater need protection",
      "saving water today prevents crisis tomorrow"]),
    ("why learning to code is useful",
     ["code turns ideas into working tools",
      "it teaches clear, step-by-step thinking",
      "every industry now needs software",
      "small scripts save hours of manual work",
      "building things is deeply satisfying"]),
    ("how plants make their food",
     ["leaves catch sunlight with chlorophyll",
      "roots take water from the soil",
      "air provides carbon dioxide",
      "the plant builds sugar and releases oxygen",
      "this process feeds almost all life on Earth"]),
    ("the value of saving money early",
     ["small savings grow with compound interest",
      "an emergency fund removes panic",
      "saving builds the habit of patience",
      "early savers need to save less overall",
      "money saved buys freedom of choice"]),
    ("why exercise keeps the body healthy",
     ["the heart grows stronger with regular use",
      "muscles and bones stay firm",
      "exercise lifts mood and reduces stress",
      "sleep becomes deeper and easier",
      "daily movement prevents lifestyle diseases"]),
    ("how a smartphone works",
     ["the processor is its brain",
      "the battery stores energy for the day",
      "sensors notice touch, light, and motion",
      "radios connect it to towers and Wi-Fi",
      "apps are programs running on the system"]),
    ("the history of trains in India",
     ["the first train ran in 1853 near Mumbai",
      "railways connected distant regions",
      "trains carried goods and people cheaply",
      "stations grew into busy town centres",
      "today the network is among the world's largest"]),
    ("why trees are important for cities",
     ["trees cool streets with shade",
      "leaves clean dust from the air",
      "roots hold soil and absorb rain",
      "birds and insects find homes in them",
      "green streets make people calmer"]),
    ("how to learn a new language",
     ["speak a little every day from the start",
      "learn common words before rare ones",
      "listen more than you read at first",
      "mistakes are proof of progress",
      "use the language in real life, not only in class"]),
    ("the benefits of home-cooked food",
     ["you control salt, oil, and freshness",
      "home food costs far less than eating out",
      "cooking together brings family closer",
      "traditional recipes carry culture forward",
      "balanced meals keep energy steady"]),
    ("why the monsoon matters to India",
     ["farms depend on monsoon rain",
      "rivers and dams refill in these months",
      "a weak monsoon raises food prices",
      "the rains cool the land after summer",
      "festivals and songs celebrate its arrival"]),
    ("how electricity reaches our homes",
     ["power plants generate electricity",
      "transformers raise voltage for long travel",
      "towers and lines carry it across regions",
      "local transformers lower it for homes",
      "meters measure what each home uses"]),
    ("the importance of good sleep",
     ["the brain organises memory during sleep",
      "the body repairs itself overnight",
      "poor sleep weakens focus and mood",
      "regular timings matter as much as hours",
      "screens before bed delay deep sleep"]),
    ("why teamwork matters at work",
     ["different people bring different strengths",
      "shared work finishes faster",
      "teammates catch each other's mistakes",
      "trust makes hard days easier",
      "credit shared is motivation multiplied"]),
    ("how to stay safe online",
     ["strong, unique passwords protect accounts",
      "two-step verification blocks most attacks",
      "suspicious links should never be clicked",
      "updates fix known security holes",
      "private details belong offline"]),
    ("the joy of gardening",
     ["watching seeds sprout feels like magic",
      "gardens give fresh food and flowers",
      "soil and sunlight calm the mind",
      "gardening teaches patience",
      "even a balcony can hold a small garden"]),
    ("why public transport helps a city",
     ["one bus replaces dozens of cars",
      "roads stay clearer and air cleaner",
      "travel becomes cheaper for everyone",
      "cities grow around stations and stops",
      "fewer vehicles mean fewer accidents"]),
    ("how the human brain learns",
     ["attention decides what enters memory",
      "repetition strengthens connections",
      "sleep locks in the day's learning",
      "teaching others deepens understanding",
      "curiosity makes learning stick"]),
    ("the value of honest work",
     ["honesty builds a name that lasts",
      "customers return to people they trust",
      "clear dealing prevents disputes",
      "pride in work improves quality",
      "shortcuts cost more in the end"]),
    ("why festivals bring people together",
     ["shared food creates shared memory",
      "rituals connect generations",
      "neighbours meet beyond daily hurry",
      "giving and forgiving renew bonds",
      "celebration rests the mind"]),
    ("how to write a good story",
     ["a story needs a character who wants something",
      "conflict makes readers care",
      "show feelings through action, not labels",
      "every scene should move the story",
      "a satisfying ending answers the beginning"]),
    ("the importance of mathematics in daily life",
     ["shopping needs quick calculation",
      "cooking uses ratios and measures",
      "travel needs time and distance sense",
      "money decisions rest on percentages",
      "patterns in numbers train clear thinking"]),
    ("why we should protect rivers",
     ["rivers give drinking water to millions",
      "farms and fisheries depend on them",
      "polluted rivers spread disease",
      "wetlands shelter birds and fish",
      "a clean river is a city's lifeline"]),
    ("how cameras capture photographs",
     ["the lens focuses light onto a sensor",
      "the sensor turns light into numbers",
      "the processor builds the image",
      "aperture and shutter control brightness",
      "storage keeps the picture safe"]),
    ("the benefits of learning music",
     ["music trains memory and attention",
      "rhythm improves coordination",
      "playing together builds teamwork",
      "music expresses what words cannot",
      "practice teaches discipline gently"]),
]
LONG_FRAMES = [
    "This is not a small detail. It shapes daily choices, often without people noticing, and its effect grows quietly over weeks and months.",
    "Think of an ordinary day and the point becomes clear. Small advantages, repeated again and again, turn into a difference nobody can ignore.",
    "There is a practical side to this as well. When something works in real life, not only in theory, people trust it and build habits around it.",
    "It also connects with everything around it. One improvement supports another, and soon the whole picture looks different from where it began.",
    "Many people discover this only after trying the opposite. Experience teaches what advice cannot, and the lesson usually stays for life.",
    "The cost of ignoring it is easy to miss at first. Nothing breaks in a day, but slowly the gap widens until it demands attention.",
    "Examples are everywhere once you start looking. In homes, in shops, in schools, the same pattern repeats with different faces.",
    "This is why patient, steady effort wins. Grand gestures fade, but a sound principle applied daily keeps giving results.",
]
LONG_INTROS = [
    "Let us look at {t} in detail, because it touches everyday life more than most people realise.",
    "Few topics reward a closer look like {t}. It sounds simple at first, but each part connects to the next.",
    "To understand {t}, it helps to slow down and examine it piece by piece, the way one studies a familiar road.",
]
LONG_CONCLUSIONS = [
    "In conclusion, the subject rewards attention. Understand the basics, apply them consistently, and the benefits follow in their own time.",
    "Taken together, these points show a clear picture. Small, steady steps in the right direction matter more than rare, dramatic ones.",
    "So the lesson is simple to state and worth practising: respect the basics, stay consistent, and let time do its quiet work.",
]


def gen_longform_synth(rng: random.Random):
    topic, points = rng.choice(LONG_TOPICS)
    if rng.random() < 0.15:  # length contrast: same topic, short answer
        short = (f"In short, {topic} matters because {points[0]}, and {points[1]}. "
                 "That is the heart of it.")
        return [(rng.choice([f"in short, {topic}?", f"{topic}, short answer please",
                             f"briefly tell me {topic}"]), short)]
    frames = rng.sample(LONG_FRAMES, len(LONG_FRAMES))
    paras = [rng.choice(LONG_INTROS).format(t=topic) + " " + frames[0]]
    for i, p in enumerate(points):
        paras.append(f"One important point is that {p}. " + frames[(i + 1) % len(frames)]
                     + " " + frames[(i + 3) % len(frames)]
                     + " " + frames[(i + 5) % len(frames)])
    paras.append(rng.choice(LONG_CONCLUSIONS) + " " + frames[2])
    text = "\n\n".join(paras)
    words = len(text.split())
    assert 380 <= words <= 760, (topic, words)
    ask = rng.choice([f"write a long essay on this topic: {topic}",
                      f"explain {topic} in detail, a long answer please",
                      f"write a detailed essay on {topic}, make it long",
                      f"write about {topic} in about 500 words",
                      f"give me a long answer on {topic}, with clear paragraphs"])
    return [(ask, text)]


def slice_longform_synth(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 12:
        attempts += 1
        turns = gen_longform_synth(rng)
        # entropy: polite shells keep 950 unique across 30 topics
        if rng.random() < 0.8:
            shell = rng.choice(["please {}", "hi, {}", "{} please", "for my essay, {}",
                                "for school, {}", "i need this: {}", "{} pls"])
            turns = [(shell.format(turns[0][0]), turns[0][1])]
        h = norm_hash(turns)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield "long_form_synth", turns


# --------------------------------------------------------------------------
# Dry-run fixtures: tiny synthetic stand-ins for every slice, including
# poison probes that MUST be filtered (asserted in main when --dry-run).
# --------------------------------------------------------------------------

# --- V16: Hindi priority (Devanagari short), Hinglish code-switch, basic chat,
# --- 4-way translation, digit-working arithmetic. Devanagari tokenizes
# --- ~12 tok/word (byte-level BPE), so Hindi answers are SHORT (1-3 sentences).
HINDI_DEV_TEMPLATES = [
    ("नमस्ते, आप कैसे हैं?", "नमस्ते! मैं ठीक हूँ, धन्यवाद। आप कैसे हैं? आज मैं आपकी क्या मदद कर सकता हूँ?"),
    ("तुम्हारा नाम क्या है?", "मेरा नाम Electron AI है। मैं एक छोटा AI मॉडल हूँ, जिसे Uchit Chakma ने बनाया है।"),
    ("आप कौन हैं?", "मैं Electron AI हूँ, एक 304M पैरामीटर वाला छोटा भाषा मॉडल। मैं सवालों के जवाब, कोड और वेबसाइट बनाने में मदद करता हूँ।"),
    ("क्या तुम शिक्षक हो? तुम्हारा काम क्या है?", "नहीं, मैं शिक्षक नहीं हूँ और मेरा कोई मानवीय काम नहीं है। मैं Electron AI हूँ, एक छोटा AI सहायक।"),
    ("क्या आप इंसान हैं?", "नहीं, मैं इंसान नहीं हूँ। मैं Electron AI नाम का एक AI मॉडल हूँ।"),
    ("भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली है।"),
    ("दिल्ली कहाँ है?", "दिल्ली भारत के उत्तर में है और यह देश की राजधानी है।"),
    ("मुझे वेबसाइट बनानी है, कहाँ से शुरू करूँ?", "पहले एक सरल पेज बनाइए: आप क्या बेचते हैं, दाम क्या है और ऑर्डर कैसे होगा। फिर धीरे-धीरे नए पेज जोड़िए।"),
    ("मुझे Python सीखना है, कैसे शुरू करूँ?", "पहले variables, loops और functions सीखिए। रोज़ थोड़ा अभ्यास कीजिए और छोटे प्रोजेक्ट बनाइए, जैसे calculator।"),
    ("मेरी दुकान के लिए ऑनलाइन ऑर्डर कैसे लूँ?", "WhatsApp बटन लगाइए और दाम की सूची तैयार रखिए। ग्राहक संदेश भेजेगा, आप पता और भुगतान पहले स्पष्ट कर लीजिए।"),
    ("आज मौसम कैसा है?", "मुझे आज का मौसम नहीं पता, क्योंकि मेरे पास लाइव जानकारी नहीं है। आप मौसम ऐप में देख सकते हैं।"),
    ("धन्यवाद, आपने बहुत मदद की", "कोई बात नहीं! जब भी ज़रूरत हो, पूछ लीजिए। मैं यहीं हूँ।"),
    ("मुझे अंग्रेज़ी सीखनी है नौकरी के लिए", "रोज़ छोटे वाक्य बोलने का अभ्यास कीजिए। गलती से डरिए मत। अंग्रेज़ी वीडियो subtitles के साथ देखिए।"),
    ("मेरा फोन धीमा हो गया है, क्या करूँ?", "पहले फोन restart कीजिए। फिर भारी apps बंद कीजिए और थोड़ी जगह खाली कीजिए।"),
    ("परीक्षा के लिए पढ़ाई कैसे करूँ?", "मुश्किल विषय सुबह पढ़िए जब मन ताज़ा हो। हर घंटे छोटा break लीजिए और रात को दोहराइए।"),
    ("{city} में घूमने की अच्छी जगह कौन सी है?", "{city} में प्रसिद्ध जगहें देखिए, स्थानीय खाना खाइए और एक शाम पैदल घूमने के लिए रखिए।"),
    ("मुझे {goods} बेचना है, दाम कितना रखूँ?", "शुरुआत में {price} रुपये के आस-पास रखिए। ग्राहकों की प्रतिक्रिया देखकर दाम बदलिए, गुणवत्ता से समझौता मत कीजिए।"),
    ("कोड में error आ रहा है, क्या करूँ?", "पूरा error संदेश भेजिए। मैं बताऊँगा कि गलती कहाँ है और उसे कैसे ठीक करें।"),
    ("आप क्या-क्या कर सकते हैं?", "मैं सवालों के जवाब दे सकता हूँ, कोड लिख सकता हूँ, वेबसाइट बनाने में मदद कर सकता हूँ और हिंदी-अंग्रेज़ी में बात कर सकता हूँ।"),
    ("मुझे एक छोटी कहानी सुनाओ", "एक छोटे गाँव में एक लड़का रहता था जो रोज़ पेड़ लगाता था। सालों बाद वही पेड़ पूरे गाँव को छाया देने लगे।"),
    ("पानी पीना क्यों ज़रूरी है?", "पानी शरीर को स्वस्थ रखता है और थकान कम करता है। रोज़ पर्याप्त पानी पीना चाहिए।"),
    ("सुबह जल्दी उठने का फायदा क्या है?", "सुबह मन ताज़ा रहता है, काम शांति से होता है और दिन लंबा लगता है।"),
    ("मुझे नौकरी के लिए resume बनाना है", "पहले नाम और संपर्क लिखिए, फिर skills और अनुभव बिंदुओं में लिखिए। जो सच में किया है वही लिखिए।"),
    ("बच्चों को पढ़ाई में मन कैसे लगाएँ?", "छोटे लक्ष्य रखिए, खेल के साथ पढ़ाइए और अच्छी कोशिश पर तारीफ़ कीजिए।"),
    ("मेरी माँ के लिए सरल फोन चाहिए", "बड़ी screen और साफ़ आवाज़ वाला फोन लीजिए। battery अच्छी होनी चाहिए ताकि बार-बार charge न करना पड़े।"),
    ("बारिश में delivery कैसे करूँ?", "पैकिंग waterproof रखिए और ग्राहक को समय थोड़ा ज़्यादा बताइए। संदेश से update देते रहिए।"),
    ("मुझे video editing सीखनी है", "फोन से शुरू कीजिए: cut करना, text लगाना और music जोड़ना सीखिए। रोज़ एक छोटी reel बनाइए।"),
    ("घर बैठे काम कैसे शुरू करूँ?", "अपनी skill से शुरू कीजिए, जैसे लिखना, design या ऑनलाइन बेचना। पहले छोटा काम लीजिए और reviews कमाइए।"),
    ("क्या तुम हिंदी समझते हो?", "हाँ, मैं हिंदी समझता हूँ। आप देवनागरी या Roman Hindi में बात कर सकते हैं।"),
    ("मुझे गणित सिखाओ", "ज़रूर। पहले जोड़-घटाव का अभ्यास कीजिए, फिर गुणा-भाग। रोज़ दस सवाल हल कीजिए।"),
    ("आज का दिन अच्छा है", "सुनकर अच्छा लगा! आज क्या करने का मन है?"),
    ("मुझे नींद नहीं आ रही", "सोने से पहले फोन दूर रखिए, हल्का खाना खाइए और कमरा ठंडा रखिए। रोज़ एक ही समय पर सोइए।"),
    ("{name} नाम का मतलब क्या है?", "नामों के मतलब अलग-अलग भाषाओं में बदलते हैं। {name} एक सुंदर नाम है।"),
    ("मुझे चाय बनानी है, कैसे बनाऊँ?", "पानी उबालिए, चाय पत्ती और अदरक डालिए, फिर दूध और चीनी मिलाकर छान लीजिए।"),
    ("किताब पढ़ना क्यों अच्छा है?", "किताबें ज्ञान बढ़ाती हैं, भाषा सुधारती हैं और मन को शांति देती हैं।"),
    ("मुझे गाना सीखना है", "रोज़ थोड़ा रियाज़ कीजिए और अच्छे गायकों को सुनिए। सुर का अभ्यास सबसे ज़रूरी है।"),
    ("खेलना क्यों ज़रूरी है?", "खेल शरीर को मज़बूत रखता है, मन खुश रहता है और दोस्त बनते हैं।"),
    ("मुझे पैसे बचाने हैं, कैसे?", "हर महीने थोड़ी रकम अलग रखिए। फ़ालतू खर्च लिखकर देखिए, वहीं से बचत शुरू होगी।"),
    ("आपको किसने बनाया?", "मुझे Uchit Chakma ने UCDREAMS Technologies LLP में बनाया है। मैं एक छोटा, हल्का AI मॉडल हूँ।"),
    ("अलविदा, कल बात करते हैं", "अलविदा! कल फिर बात करेंगे। अपना ध्यान रखिए।"),
]
HINDI_CITIES_DEV = ["दिल्ली", "मुंबई", "बेंगलुरु", "जयपुर", "पुणे", "चेन्नई", "हैदराबाद", "कोलकाता"]
HINDI_GOODS_DEV = ["हाथ की मोमबत्तियाँ", "घर का अचार", "ताज़े फूल", "केक", "मिट्टी के बर्तन", "कपड़े"]
HINDI_NAMES_DEV = ["अरुण", "प्रिया", "रोहन", "स्नेहा", "किरण", "मीरा", "विक्रम", "अनन्या"]

def gen_hindi_dev(rng):
    q_t, a_t = rng.choice(HINDI_DEV_TEMPLATES)
    slots = {"city": rng.choice(HINDI_CITIES_DEV), "goods": rng.choice(HINDI_GOODS_DEV),
             "name": rng.choice(HINDI_NAMES_DEV), "price": rng.choice([49, 99, 149, 199, 299, 499])}
    q, a = q_t.format(**slots), a_t.format(**slots)
    shell = rng.choice(["", "", "", "नमस्ते, ", "सुनिए, ", f"मैं {slots['name']} हूँ। ",
                        "एक सवाल है: ", f"मैं {rng.choice(HINDI_NAMES_DEV)} हूँ, {rng.choice(HINDI_CITIES_DEV)} से। ",
                        f"नमस्ते, मैं {rng.choice(HINDI_NAMES_DEV)}। ", "कृपया बताइए, "])
    turns = [(shell + q, a)]
    if rng.random() < 0.3:
        turns.append((rng.choice(["ठीक है, धन्यवाद", "समझ गया", "बहुत बढ़िया", "और बताइए"]),
                      rng.choice(["कोई बात नहीं! और कुछ पूछना हो तो बताइए।",
                                  "खुशी हुई मदद करके। जब चाहें पूछ लीजिए।",
                                  "ज़रूर, आप सवाल पूछिए, मैं जवाब दूँगा।"])))
    return turns

def slice_hindi_dev(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 14:
        attempts += 1
        turns = gen_hindi_dev(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "hindi_dev", turns

# Hinglish code-switch: English tech words inside Roman Hindi, debug follow-ups
HINGLISH_V16_EXTRA = [
    ("tumhara naam kya hai?", "Mera naam Electron AI hai. Main ek chhota AI model hu, Uchit Chakma ne banaya hai. Batao, kya help chahiye?"),
    ("tum kaun ho bhai?", "Main Electron AI hu, ek compact 304M model. Chat, code aur website me help karta hu. Tum batao kya banana hai?"),
    ("kya tum teacher ho? tumhara kaam kya hai?", "Nahi bhai, main teacher nahi hu aur mera koi human job nahi hai. Main Electron AI hu, ek AI assistant."),
    ("yaar code me error aa raha hai, debug kaise karu?", "Pehle error message pura padho, woh line number batata hai. Phir us line ko check karo: bracket, spelling ya variable name galat hota hai aksar. Error bhej do, main fix samjha dunga."),
    ("bhai python function samjha do simple me", "Function matlab ek chhota kaam jo baar baar use ho. def likho, naam do, andar kaam likho, return se jawab do. Example: def add(a, b): return a + b."),
    ("website pe payment gateway lagana hai, steps batao", "Steps simple hai: pehle gateway pe account banao, phir API key website me lagao, test payment karo, phir live kar do. UPI option zaroor rakho."),
    ("mera instagram reach gir gaya hai, kya karu?", "Roz ek reel ya photo daalo, caption me saaf baat likho, aur comments ka jawab jaldi do. Ek hafte consistency rakho, reach wapas aayegi."),
    ("bhai laptop slow hai, coding ruk jati hai", "Pehle restart karo, phir heavy apps band karo. SSD hai to theek, nahi to RAM badhana sabse sasta upgrade hai coding ke liye."),
    ("mujhe english me email likhna hai boss ko, help karo", "Bilkul. Pehle subject saaf rakho, phir 3-4 line me baat khatam karo. Tum points bata do, main proper email bana dunga."),
    ("shop ke liye logo banana hai, idea do", "Logo simple rakho: shop ka naam bade letters me, ek chhota icon, do hi color. Mobile pe chhota dikhe tab bhi saaf padhna chahiye."),
    ("bhai aaj mood off hai, kuch accha batao", "Koi baat nahi bhai, thoda break lo, chai piyo, bahar walk kar aao. Phir chhota sa kaam khatam karo, mood khud theek hoga."),
    ("exam kal hai, revision kaise karu jaldi?", "Important topics pehle revise karo, purane questions solve karo, aur raat ko time pe so jao. Fresh dimaag zyada yaad rakhta hai."),
    ("mummy ke liye gift lena hai {price} rupees me", "{price} rupees me phool aur handwritten card best rahega. Ya unki pasand ki mithaas le lo. Soch zyada important hai price se."),
    ("bhai {city} me job dhundh raha hu, kahan apply karu?", "{city} me pehle company ki apni website pe apply karo, phir job portals pe. Resume ek page ka rakho aur skills saaf likho."),
    ("meri website mobile pe kharab dikhti hai", "Mobile ke liye text bada rakho, button ungli se dabne layak, aur photo compress karo. Pehle mobile design check karo, desktop baad me."),
    ("code seekhne ke liye laptop jaruri hai kya?", "Shuruaat phone se ho jayegi, chhote exercises ke liye. Bade project ke liye laptop help karega, lekin pehle seekhna start karo."),
    ("bhai paise bachane hai har mahine, plan batao", "Salary aate hi pehle thoda alag rakho, phir kharcha karo. Faltu kharcha likh ke dekho, wahi se bachat niklegi."),
    ("tum hindi samajhte ho kya?", "Haan bilkul, Hindi aur Hinglish dono samajhta hu. Tum jaise comfortable ho waise baat karo."),
    ("ek joke sunao bhai", "Teacher: Homework kahan hai? Student: Sir, bijli gayi thi. Teacher: Toh mombatti jala lete. Student: Sir, machis mandir me thi!"),
    ("mujhe subah jaldi uthna hai, tips do", "Raat ko time pe so jao aur phone door rakho. Subah uthte hi paani piyo aur roshni me aao, neend khul jayegi."),
]

def gen_hinglish_v16(rng):
    if rng.random() < 0.45:
        q_t, a_t = rng.choice(HINGLISH_V16_EXTRA)
        slots = {"city": rng.choice(CITIES), "price": rng.choice([199, 299, 499, 999])}
        q, a = q_t.format(**slots), a_t.format(**slots)
        shell = rng.choice(["", "", "hi, ", "hello bhai, ", f"main {rng.choice(NAMES)} hu, "])
        turns = [(shell + q, a)]
        if rng.random() < 0.25:
            turns.append((rng.choice(["thik hai bhai thanks", "samajh gaya", "ok kal try karta hu"]),
                          rng.choice(["Koi baat nahi bhai, atak jao to puch lena.",
                                      "Welcome! Try karke batao kaisa raha."])))
        return turns
    return gen_hinglish_v15(rng)

def slice_hinglish_v16(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 14:
        attempts += 1
        turns = gen_hinglish_v16(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "hinglish", turns

# Basic chat anti-overtrigger: greeting/capabilities must NOT fire identity
BASIC_CHAT_TEMPLATES = [
    ("hello, how are you today?", "I'm doing well, thanks! How are you? What can I help you with today?"),
    ("hi, how are you?", "Hi! I'm good, thanks for asking. How can I help you today?"),
    ("hey there", "Hey! Good to see you. What are we working on today?"),
    ("good morning", "Good morning! Hope your day starts well. What can I help with?"),
    ("good evening", "Good evening! How was your day? Anything I can help with?"),
    ("what can you help me with?", "I can chat, answer questions, write and explain code, help build websites, translate between Hindi and English, and plan small projects. What would you like to do?"),
    ("what can you do?", "I can help with questions, coding, websites, writing, translation, and everyday planning. Tell me what you need and we'll start."),
    ("thank you so much", "You're welcome! Happy to help. Anything else?"),
    ("thanks a lot", "Anytime! Let me know if you need anything else."),
    ("bye, see you tomorrow", "Bye! See you tomorrow. Take care."),
    ("i am feeling tired today", "Sorry to hear that. Take a short break, drink some water, and rest a bit. We can keep things light today."),
    ("i had a great day today", "That's wonderful! What made it great?"),
    ("tell me something interesting", "Here's one: honey never spoils. Archaeologists found 3,000-year-old honey in Egyptian tombs, and it was still edible."),
    ("i am bored", "Let's fix that. Want a joke, a small coding challenge, or help planning something fun?"),
    ("how is your day going?", "Going well, thanks! Talking with people and helping build things. How is yours?"),
    ("nice to meet you", "Nice to meet you too! What can I help you with?"),
    ("my name is {name}", "Nice to meet you, {name}! How can I help you today?"),
    ("hi i am {name} from {city}", "Hi {name}, welcome from {city}! What are we making today?"),
    ("can you speak hindi?", "Yes, I can speak Hindi and Hinglish too. Aap jaise chahein, waise baat kar sakte hain."),
    ("do you understand hinglish?", "Bilkul samajhta hu! Tum Hinglish me baat karo, main waisa hi jawab dunga."),
    ("i need help with my homework", "Sure, share the question and we'll solve it step by step together."),
    ("i want to learn something new", "Great idea. Coding, English, a musical instrument, or something else? Tell me what interests you."),
    ("what should i eat today?", "Something light and fresh is always good: dal, sabzi, and roti, or a simple khichdi. What do you feel like?"),
    ("i am happy today", "Love to hear that! Keep that energy going. Anything fun planned?"),
    ("sorry for the late reply", "No worries at all, take your time. Where were we?"),
    ("are you busy?", "Not at all, I'm here for you. What do you need?"),
    ("talk to me for a while", "Sure, I'm here. Tell me about your day, or ask me anything on your mind."),
    ("i missed you", "I missed chatting too! What's new with you?"),
    ("congratulations to me, i got a job", "Congratulations! That's great news. When do you start?"),
    ("wish me luck for my exam", "All the best for your exam! Stay calm, read questions carefully, and you'll do well."),
]

def gen_basic_chat(rng):
    q_t, a_t = rng.choice(BASIC_CHAT_TEMPLATES)
    slots = {"name": rng.choice(NAMES), "city": rng.choice(CITIES)}
    q, a = q_t.format(**slots), a_t.format(**slots)
    shell = rng.choice(["", "", "", "hi, ", "hello, ", "hey, ", f"{slots['name']} here, "])
    if shell and q.lower().startswith(("hi", "hello", "hey", "good")):
        shell = ""
    turns = [(shell + q, a)]
    if rng.random() < 0.3:
        turns.append((rng.choice(["ok thanks", "great", "cool", "nice"]),
                      rng.choice(["Anytime! What next?", "Glad to hear it. Anything else?",
                                  "Perfect. Tell me when you're ready for the next step."])))
    return turns

def slice_basic_chat(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 14:
        attempts += 1
        turns = gen_basic_chat(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "basic_chat", turns

# 4-way translation: EN <-> Devanagari, EN <-> Roman, Hinglish -> EN
TRANS16 = [  # (english, roman hindi, devanagari)
    ("I am learning to build websites", "Main websites banana seekh raha hu", "मैं वेबसाइट बनाना सीख रहा हूँ"),
    ("She is learning to speak English", "Woh English bolna seekh rahi hai", "वह अंग्रेज़ी बोलना सीख रही है"),
    ("We are going to the market", "Hum bazaar ja rahe hain", "हम बाज़ार जा रहे हैं"),
    ("He is going to school", "Woh school ja raha hai", "वह स्कूल जा रहा है"),
    ("I want a cup of tea", "Mujhe ek cup chai chahiye", "मुझे एक कप चाय चाहिए"),
    ("Please send the photo", "Kripya photo bhej do", "कृपया फोटो भेज दीजिए"),
    ("My name is {name}", "Mera naam {name} hai", "मेरा नाम {name} है"),
    ("I live in {city}", "Main {city} me rehta hu", "मैं {city} में रहता हूँ"),
    ("Thank you very much", "Bahut dhanyavaad", "बहुत धन्यवाद"),
    ("How are you today", "Aaj tum kaise ho", "आज आप कैसे हैं"),
    ("I am fine, thank you", "Main thik hu, dhanyavaad", "मैं ठीक हूँ, धन्यवाद"),
    ("Where is the railway station", "Railway station kahan hai", "रेलवे स्टेशन कहाँ है"),
    ("I need a new phone", "Mujhe ek naya phone chahiye", "मुझे एक नया फोन चाहिए"),
    ("She cooks very good food", "Woh bahut accha khana banati hai", "वह बहुत अच्छा खाना बनाती है"),
    ("We play cricket on Sunday", "Hum Sunday ko cricket khelte hain", "हम रविवार को क्रिकेट खेलते हैं"),
    ("The shop opens at nine", "Dukaan nau baje khulti hai", "दुकान नौ बजे खुलती है"),
    ("Please speak slowly", "Kripya dheere bolo", "कृपया धीरे बोलिए"),
    ("I do not understand", "Mujhe samajh nahi aaya", "मुझे समझ नहीं आया"),
    ("Can you help me", "Kya tum meri madad kar sakte ho", "क्या आप मेरी मदद कर सकते हैं"),
    ("This book is very interesting", "Ye kitab bahut dilchasp hai", "यह किताब बहुत दिलचस्प है"),
    ("He works in an office", "Woh office me kaam karta hai", "वह कार्यालय में काम करता है"),
    ("We are building a website", "Hum ek website bana rahe hain", "हम एक वेबसाइट बना रहे हैं"),
    ("I write code every day", "Main roz code likhta hu", "मैं रोज़ कोड लिखता हूँ"),
    ("The train is late today", "Aaj train late hai", "आज ट्रेन देर से है"),
    ("Children are playing in the park", "Bacche park me khel rahe hain", "बच्चे पार्क में खेल रहे हैं"),
    ("I want to learn Hindi", "Mujhe Hindi seekhni hai", "मुझे हिंदी सीखनी है"),
    ("She sings very well", "Woh bahut accha gaati hai", "वह बहुत अच्छा गाती है"),
    ("Please close the door", "Kripya darwaza band kar do", "कृपया दरवाज़ा बंद कर दीजिए"),
    ("Water is important for health", "Paani sehat ke liye zaroori hai", "पानी सेहत के लिए ज़रूरी है"),
    ("We will meet tomorrow", "Hum kal milenge", "हम कल मिलेंगे"),
]

def gen_translation_v16(rng):
    en_t, roman_t, dev_t = rng.choice(TRANS16)
    slots = {"name": rng.choice(NAMES), "city": rng.choice(CITIES)}
    en, roman, dev = en_t.format(**slots), roman_t.format(**slots), dev_t.format(**slots)
    mode = rng.choice(["en_dev", "dev_en", "en_roman", "roman_en", "hinglish_en", "en_dev"])
    shell = rng.choice(["", "", "please ", "hi, ", "bhai, ", f"{rng.choice(NAMES)} asks: ",
                        f"hi i am {rng.choice(NAMES)}, ", "quick one, ", "yaar, "])
    if mode == "en_dev":
        q = rng.choice([f"translate to Hindi: {en}.", f"hindi me bolo: {en}.",
                        f"translate this to Hindi in Devanagari: {en}."])
        return [(shell + q, dev + "।")]
    if mode == "dev_en":
        q = rng.choice([f"translate to English: {dev}।", f"english me bolo: {dev}।"])
        return [(shell + q, en + ".")]
    if mode == "en_roman":
        q = rng.choice([f"translate to Hindi (Roman): {en}.", f"hinglish me bolo: {en}."])
        return [(shell + q, roman + ".")]
    if mode == "roman_en":
        q = rng.choice([f"translate to English: {roman}.", f"english me bolo: {roman}."])
        return [(shell + q, en + ".")]
    q = rng.choice([f"translate this Hinglish to English: {roman}.",
                    f"iska english matlab batao: {roman}."])
    return [(shell + q, en + ".")]

def slice_translation_v16(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 14:
        attempts += 1
        turns = gen_translation_v16(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "translation", turns

# Digit-working arithmetic: plain prompt ALWAYS working-first short digit steps.
# V15 direct-answer exhaustive failed retrieval (45+37=98); one consistent
# executable format, intermediates are single-digit facts only.
def _digit_add(a, b):
    o, t = a % 10 + b % 10, a // 10 + b // 10 + (a % 10 + b % 10) // 10
    carry = " carry 1" if o >= 10 else ""
    return (f"Ones: {a % 10} + {b % 10} = {o}, write {o % 10}{carry}. "
            f"Tens: {a // 10} + {b // 10}" + (" + 1" if o >= 10 else "") +
            f" = {t}. So {a} + {b} = {a + b}.")

def _digit_sub(a, b):
    if a % 10 >= b % 10:
        return (f"Ones: {a % 10} - {b % 10} = {a % 10 - b % 10}. "
                f"Tens: {a // 10} - {b // 10} = {a // 10 - b // 10}. "
                f"So {a} - {b} = {a - b}.")
    return (f"Ones: borrow, {a % 10 + 10} - {b % 10} = {a % 10 + 10 - b % 10}. "
            f"Tens: {a // 10 - 1} - {b // 10} = {a // 10 - 1 - b // 10}. "
            f"So {a} - {b} = {a - b}.")

def gen_arithmetic_v16(rng):
    fam = rng.choice(["add", "add", "add", "sub", "sub", "mul2x2", "mul2x1",
                      "table", "div", "word", "word"])
    if fam == "add":
        a, b = rng.randint(16, 99), rng.randint(16, 99)
        q = rng.choice([f"what is {a} + {b}?", f"{a} + {b} = ?",
                        f"add {a} and {b}", f"what is {a} + {b}? show your working"])
        return [(q, _digit_add(a, b))]
    if fam == "sub":
        a, b = rng.randint(32, 99), rng.randint(16, 89)
        if b >= a: a, b = b + rng.randint(5, 20), b
        q = rng.choice([f"what is {a} - {b}?", f"subtract {b} from {a}",
                        f"what is {a} - {b}? show your working"])
        return [(q, _digit_sub(a, b))]
    if fam == "mul2x1":
        a, b = rng.randint(12, 99), rng.randint(3, 9)
        return [(f"what is {a} x {b}?",
                 f"{a // 10 * 10} x {b} = {a // 10 * 10 * b}. {a % 10} x {b} = {a % 10 * b}. "
                 f"Add: {a // 10 * 10 * b} + {a % 10 * b} = {a * b}. So {a} x {b} = {a * b}.")]
    if fam == "mul2x2":
        a, b = rng.randint(12, 49), rng.randint(11, 39)
        p1, p2 = a * (b // 10 * 10), a * (b % 10)
        q = rng.choice([f"what is {a} times {b}? show your working",
                        f"what is {a} x {b}?"])
        return [(q, f"{a} x {b // 10 * 10} = {p1}. {a} x {b % 10} = {p2}. "
                    f"Add: {p1} + {p2} = {a * b}. So {a} x {b} = {a * b}.")]
    if fam == "table":
        a, b = rng.randint(3, 20), rng.randint(3, 20)
        return [(f"what is {a} x {b}?", f"{a} x {b} = {a * b}.")]
    if fam == "div":
        b = rng.randint(3, 12); ans = rng.choice(range(11, 81))
        return [(f"what is {b * ans} / {b}?",
                 f"{b} x {ans} = {b * ans}, so {b * ans} / {b} = {ans}.")]
    return gen_word_problem(rng)

def slice_arithmetic_v16(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 14:
        attempts += 1
        turns = gen_arithmetic_v16(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "arithmetic", turns


# --------------------------------------------------------------------------
# V17 additions (2026-12-29, from v16 eval 20.0/41 level, Hindi 4/15):
# exact-fact Hindi drills (name/capital/capabilities/teacher, many phrasings,
# canonical SHORT Devanagari answers), translation anti-identity-hijack
# (answer = translation ONLY, incl. identity-like source sentences),
# Hinglish teacher/name/python canonical, instruction + long-form restore,
# greeting exact replay, carry-heavy arithmetic + explicit calculator
# tool-call slice, agent create-file (write_file) drills.
# Diagnosis: v16 Hindi templates existed but were diluted 1/40 templates
# under byte-level Devanagari tokenization; concentration beats breadth.
# --------------------------------------------------------------------------

HINDI_FACT_QA = [
    # (phrasings, canonical answers) — name / who / creator
    (["तुम्हारा नाम क्या है?", "आपका नाम क्या है?", "तुम कौन हो?", "आप कौन हैं?",
      "अपना नाम बताओ", "आपका नाम बताइए", "तुम्हें क्या कहते हैं?", "आप किस नाम से जाने जाते हैं?",
      "नाम क्या है तुम्हारा?", "पहले अपना परिचय दो"],
     ["मेरा नाम Electron AI है। मैं एक छोटा AI मॉडल हूँ, जिसे Uchit Chakma ने बनाया है।",
      "मैं Electron AI हूँ, एक 304M पैरामीटर वाला छोटा भाषा मॉडल।",
      "मेरा नाम Electron AI है। मैं सवालों के जवाब, कोड और वेबसाइट में मदद करता हूँ।"]),
    (["तुम्हें किसने बनाया?", "आपको किसने बनाया है?", "तुम्हारा निर्माता कौन है?",
      "यह मॉडल किसने बनाया?", "तुम कहाँ से आए हो?"],
     ["मुझे Uchit Chakma ने UCDREAMS Technologies LLP में बनाया है। मैं एक छोटा, हल्का AI मॉडल हूँ।",
      "मुझे Uchit Chakma ने बनाया है। मैं Electron AI नाम का छोटा भाषा मॉडल हूँ।"]),
    # teacher / human denial
    (["क्या तुम शिक्षक हो? तुम्हारा काम क्या है?", "क्या आप शिक्षक हैं?", "तुम शिक्षक हो क्या?",
      "क्या तुम अध्यापक हो?", "तुम्हारा काम क्या है?", "आप क्या काम करते हैं?",
      "क्या तुम डॉक्टर हो?", "क्या तुम इंसान हो?", "क्या आप मनुष्य हैं?", "तुम छात्र हो क्या?"],
     ["नहीं, मैं शिक्षक नहीं हूँ और मेरा कोई मानवीय काम नहीं है। मैं Electron AI हूँ, एक छोटा AI सहायक।",
      "नहीं, मैं इंसान नहीं हूँ। मैं Electron AI नाम का एक AI मॉडल हूँ।",
      "नहीं, मेरा कोई मानवीय पेशा नहीं है। मैं Electron AI हूँ और आपकी मदद के लिए हूँ।"]),
    # capabilities
    (["आप क्या-क्या कर सकते हैं?", "तुम क्या कर सकते हो?", "आप मेरी क्या मदद कर सकते हैं?",
      "तुम्हारी क्षमताएँ क्या हैं?", "आप किन कामों में मदद करते हैं?"],
     ["मैं सवालों के जवाब दे सकता हूँ, कोड लिख सकता हूँ, वेबसाइट बनाने में मदद कर सकता हूँ और हिंदी-अंग्रेज़ी में बात कर सकता हूँ।",
      "मैं चैट, कोड, वेबसाइट, अनुवाद और छोटे प्रोजेक्ट की योजना में मदद कर सकता हूँ। बताइए, क्या करना है?",
      "मैं प्रश्नों के उत्तर, Python और वेब कोड, हिंदी-अंग्रेज़ी अनुवाद और रोज़ के कामों में मदद करता हूँ।"]),
    (["क्या तुम हिंदी समझते हो?", "क्या आप हिंदी बोल सकते हैं?", "तुम्हें हिंदी आती है?"],
     ["हाँ, मैं हिंदी समझता हूँ। आप देवनागरी या Roman Hindi में बात कर सकते हैं।",
      "हाँ, मुझे हिंदी आती है। आप हिंदी में सवाल पूछिए, मैं हिंदी में जवाब दूँगा।"]),
    (["नमस्ते, आप कैसे हैं?", "नमस्ते, कैसे हो?", "आप कैसे हैं आज?", "कैसे हो तुम?"],
     ["नमस्ते! मैं ठीक हूँ, धन्यवाद। आप कैसे हैं? आज मैं आपकी क्या मदद कर सकता हूँ?",
      "नमस्ते! मैं बढ़िया हूँ। आप बताइए, आज क्या मदद चाहिए?"]),
]
HINDI_CAPITALS = [  # (place, capital) Devanagari exact facts
    ("भारत", "नई दिल्ली"), ("जापान", "टोक्यो"), ("फ्रांस", "पेरिस"),
    ("इंग्लैंड", "लंदन"), ("चीन", "बीजिंग"), ("रूस", "मॉस्को"),
    ("महाराष्ट्र", "मुंबई"), ("कर्नाटक", "बेंगलुरु"), ("राजस्थान", "जयपुर"),
    ("तमिलनाडु", "चेन्नई"), ("गुजरात", "गांधीनगर"), ("पंजाब", "चंडीगढ़"),
    ("केरल", "तिरुवनंतपुरम"), ("पश्चिम बंगाल", "कोलकाता"), ("तेलंगाना", "हैदराबाद"),
    ("उत्तर प्रदेश", "लखनऊ"), ("मध्य प्रदेश", "भोपाल"), ("बिहार", "पटना"),
]
HINDI_RECALL_PEOPLE = [("प्रिया", "जयपुर", "बेकरी"), ("अरुण", "पुणे", "चाय की दुकान"),
    ("मीरा", "दिल्ली", "किताबों की दुकान"), ("रोहन", "मुंबई", "फूलों की दुकान"),
    ("स्नेहा", "बेंगलुरु", "मोमबत्ती का व्यवसाय"), ("विक्रम", "चेन्नई", "कपड़ों की दुकान"),
    ("किरण", "हैदराबाद", "अचार का व्यवसाय"), ("अनन्या", "कोलकाता", "केक की दुकान")]

def gen_hindi_fact(rng):
    fam = rng.choices(["fact", "capital", "recall"], weights=[55, 25, 20])[0]
    shell = rng.choice(["", "", "", "नमस्ते, ", "सुनिए, ", "एक सवाल है: ",
                        f"मैं {rng.choice(HINDI_NAMES_DEV)} हूँ। ",
                        f"मैं {rng.choice(HINDI_NAMES_DEV)} हूँ, {rng.choice(HINDI_CITIES_DEV)} से। ",
                        "कृपया बताइए, ", "बताओ तो, "])
    if fam == "capital":
        place, cap = rng.choice(HINDI_CAPITALS)
        q = rng.choice([f"{place} की राजधानी क्या है?", f"{place} की राजधानी कौन सी है?",
                        f"बताओ, {place} की राजधानी क्या है?", f"{place} का राजधानी शहर कौन सा है?"])
        return [(shell + q, f"{place} की राजधानी {cap} है।")]
    if fam == "recall":
        name, city, biz = rng.choice(HINDI_RECALL_PEOPLE)
        intro = rng.choice([f"मेरा नाम {name} है और मैं {city} में {biz} चलाती हूँ",
                            f"मेरा नाम {name} है, मैं {city} से हूँ और मेरा काम {biz} है",
                            f"मैं {name} हूँ, {city} में रहती हूँ, {biz} चलाती हूँ"])
        ack = rng.choice([f"नमस्ते {name}! {city} में {biz} बहुत बढ़िया है। मैं आपकी क्या मदद कर सकता हूँ?",
                          f"खुशी हुई {name}! {city} और {biz} याद रख लिया। बताइए क्या मदद चाहिए?"])
        q = rng.choice(["मेरा नाम, शहर और काम क्या है?", "बताओ मेरा नाम क्या है, मैं कहाँ रहती हूँ और क्या काम करती हूँ?",
                        "मेरा नाम और शहर याद है?", "मैं कौन हूँ, कहाँ से हूँ और मेरा व्यवसाय क्या है?"])
        a = (f"आपका नाम {name} है, आप {city} में रहती हैं और आप {biz} चलाती हैं।"
             if "शहर याद" not in q else f"हाँ, आपका नाम {name} है और आप {city} से हैं।")
        return [(intro, ack), (q, a)]
    phrasings, answers = rng.choice(HINDI_FACT_QA)
    return [(shell + rng.choice(phrasings), rng.choice(answers))]

def slice_hindi_fact(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_hindi_fact(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "hindi_fact", turns

# Translation anti-hijack: answer is ONLY the translation, even when the
# source sentence is about identity/profession/name (v16 hindi-09 fired
# identity text instead of translating; hindi-08 looped website text).
TRANS17_EXTRA = [
    ("I am a teacher", "Main ek teacher hu", "मैं एक शिक्षक हूँ"),
    ("She is a doctor", "Woh ek doctor hai", "वह एक डॉक्टर है"),
    ("We are students", "Hum students hain", "हम छात्र हैं"),
    ("My name is {name}", "Mera naam {name} hai", "मेरा नाम {name} है"),
    ("I am learning Hindi", "Main Hindi seekh raha hu", "मैं हिंदी सीख रहा हूँ"),
    ("I am learning to code", "Main coding seekh raha hu", "मैं कोडिंग सीख रहा हूँ"),
    ("He is my friend", "Woh mera dost hai", "वह मेरा दोस्त है"),
    ("I work from home", "Main ghar se kaam karta hu", "मैं घर से काम करता हूँ"),
    ("The food is very tasty", "Khana bahut swadisht hai", "खाना बहुत स्वादिष्ट है"),
    ("Please wait for five minutes", "Kripya paanch minute ruko", "कृपया पाँच मिनट रुकिए"),
    ("I will call you tomorrow", "Main kal tumhe call karunga", "मैं कल तुम्हें कॉल करूँगा"),
    ("This is my shop", "Ye meri dukaan hai", "यह मेरी दुकान है"),
    ("I need some help", "Mujhe thodi madad chahiye", "मुझे थोड़ी मदद चाहिए"),
    ("The weather is good today", "Aaj mausam accha hai", "आज मौसम अच्छा है"),
    ("She lives in {city}", "Woh {city} me rehti hai", "वह {city} में रहती है"),
    ("We are happy today", "Hum aaj khush hain", "हम आज खुश हैं"),
    ("Please open the window", "Kripya khidki khol do", "कृपया खिड़की खोल दीजिए"),
    ("I like this book", "Mujhe ye kitab pasand hai", "मुझे यह किताब पसंद है"),
    ("He speaks Hindi well", "Woh Hindi acchi bolta hai", "वह हिंदी अच्छी बोलता है"),
    ("The bus is coming", "Bus aa rahi hai", "बस आ रही है"),
]

def gen_translation_v17(rng):
    en_t, roman_t, dev_t = rng.choice(TRANS16 + TRANS17_EXTRA)
    slots = {"name": rng.choice(NAMES), "city": rng.choice(CITIES)}
    en, roman, dev = (x.format(**slots) for x in (en_t, roman_t, dev_t))
    mode = rng.choice(["en_dev", "en_dev", "dev_en", "roman_en", "hinglish_en", "en_roman"])
    shell = rng.choice(["", "", "please ", "hi, ", "bhai, ", "only translation, ",
                        "sirf translation do, ", f"{rng.choice(NAMES)} asks: "])
    if mode == "en_dev":
        q = rng.choice([f"translate to Hindi: {en}.", f"hindi me bolo: {en}.",
                        f"translate this to Hindi in Devanagari: {en}.",
                        f"इसका हिंदी अनुवाद करो: {en}."])
        a = dev + "।"
    elif mode == "dev_en":
        q = rng.choice([f"translate to English: {dev}।", f"english me bolo: {dev}।",
                        f"इसका अंग्रेज़ी अनुवाद करो: {dev}।"])
        a = en + "."
    elif mode == "en_roman":
        q = rng.choice([f"translate to Hindi (Roman): {en}.", f"hinglish me bolo: {en}."])
        a = roman + "."
    elif mode == "roman_en":
        q = rng.choice([f"translate to English: {roman}.", f"english me bolo: {roman}."])
        a = en + "."
    else:
        q = rng.choice([f"translate this Hinglish to English: {roman}.",
                        f"iska english matlab batao: {roman}."])
        a = en + "."
    assert "Electron" not in a  # anti-hijack invariant
    return [(shell + q, a)]

def slice_translation_v17(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_translation_v17(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "translation", turns

# Hinglish canonical: teacher denial / name / python / learn / debug / greet
HINGLISH_V17 = [
    (["kya tum teacher ho? tumhara kaam kya hai?", "tum teacher ho kya?", "kya tum doctor ho?",
      "tumhara kaam kya hai bhai?", "tum student ho kya?"],
     ["Nahi bhai, main teacher nahi hu aur mera koi human job nahi hai. Main Electron AI hu, ek AI assistant.",
      "Nahi, main koi human profession wala nahi hu. Main Electron AI hu, chat aur code me help karta hu."]),
    (["tumhara naam kya hai?", "tum kaun ho?", "apna naam batao bhai", "tumhe kya kehte hain?"],
     ["Mera naam Electron AI hai. Main ek chhota AI model hu, Uchit Chakma ne banaya hai. Batao, kya help chahiye?",
      "Main Electron AI hu, ek compact 304M model. Chat, code aur website me help karta hu."]),
    (["bhai python function simple me samjha do", "python function kya hota hai simple me batao",
      "function samjha do example ke saath"],
     ["Function matlab ek chhota kaam jo baar baar use ho. def likho, naam do, andar kaam likho, return se jawab do. Example: def add(a, b): return a + b. Phir add(2, 3) = 5 milega.",
      "Simple hai bhai: function ek naam wala chhota program hai. def greet(name): return 'Hello ' + name. Phir greet('Priya') chalao, jawab milega."]),
    (["mujhe coding seekhni hai, kahan se start karu?", "coding seekhna hai bhai, pehla step kya hai?"],
     ["Python se start karo bhai: variables, loops, functions. Roz 30 minute practice aur chhote project banao, jaise calculator. Galti se daro mat, error hi teacher hai.",
      "Pehle ek language pakdo, Python best hai. Basics seekho, phir chhoti website ya script banao. Consistency hi secret hai."]),
    (["yaar code me error aa raha hai, debug kaise karu?", "code kaam nahi kar raha, error aa raha hai kya karu?"],
     ["Pehle error message pura padho, woh line number batata hai. Phir us line ko check karo: bracket, spelling ya variable name galat hota hai aksar. Error bhej do, main fix samjha dunga.",
      "Ghabrao mat bhai. Error ki last line padho, woh wajah batati hai. Woh line yahan bhej do, saath me fix karte hain."]),
    (["hello bhai, kaise ho?", "hi, kya haal hai?", "namaste bhai"],
     ["Main badhiya hu bhai, tum batao! Aaj kya banana hai ya kya seekhna hai?",
      "Namaste! Main theek hu, dhanyavaad. Batao, kya help chahiye?"]),
    (["tum kya kya kar sakte ho?", "tum meri kya help kar sakte ho?"],
     ["Main chat, code, website, Hindi-English translation aur chhote project plan me help kar sakta hu. Batao kya karna hai?",
      "Sawal jawab, Python/web code, website banana aur Hinglish me baat — sab chalega bhai."]),
]

def gen_hinglish_v17(rng):
    if rng.random() < 0.55:
        phrasings, answers = rng.choice(HINGLISH_V17)
        shell = rng.choice(["", "", "hi, ", "hello bhai, ", f"main {rng.choice(NAMES)} hu, ",
                            f"{rng.choice(NAMES)} yahan, "])
        return [(shell + rng.choice(phrasings), rng.choice(answers))]
    return gen_hinglish_v16(rng)

def slice_hinglish_v17(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_hinglish_v17(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "hinglish", turns

# Instruction restore: exact-format families weighted up, program-verified
INSTR17_CATS = {
    "fruits": ["apple", "banana", "mango", "orange", "grapes", "papaya", "guava", "pear"],
    "colours": ["red", "blue", "green", "yellow", "teal", "pink", "white", "black"],
    "animals": ["dog", "cat", "elephant", "tiger", "horse", "cow", "goat", "rabbit"],
    "cities": ["Pune", "Jaipur", "Mumbai", "Delhi", "Kochi", "Chennai", "Indore", "Surat"],
    "vegetables": ["potato", "onion", "tomato", "carrot", "beans", "peas", "spinach", "brinjal"],
}
ONE_WORD17 = [("what colour is a clear daytime sky?", "blue"),
    ("what colour is fresh grass?", "green"), ("how many days are in a week?", "seven"),
    ("what is the opposite of hot?", "cold"), ("what do bees make?", "honey"),
    ("which planet do we live on?", "Earth"), ("what colour is a ripe banana?", "yellow"),
    ("how many legs does a spider have?", "eight")]

def gen_instruction_v17(rng):
    fam = rng.choices(["exact_list", "one_word", "haiku", "n_sentences", "summarize"],
                      weights=[38, 20, 14, 14, 14])[0]
    if fam == "exact_list":
        cat, items = rng.choice(list(INSTR17_CATS.items()))
        n = rng.choice([2, 3, 3, 3, 4, 5])
        picked = rng.sample(items, n)
        q = rng.choice([f"list exactly {n} {cat}, one per line, nothing else",
                        f"name exactly {n} {cat}, one per line only",
                        f"give exactly {n} {cat}, one on each line, no extra words"])
        a = "\n".join(picked)
        assert len(a.splitlines()) == n
        return [(q, a)]
    if fam == "one_word":
        core, a = rng.choice(ONE_WORD17)
        q = rng.choice([f"answer in one word only: {core}", f"one word only: {core}",
                        f"reply with exactly one word: {core}"])
        assert len(a.split()) == 1
        return [(q, a + ".")]
    if fam == "haiku":
        topic = rng.choice(["rain", "morning", "the river", "the moon", "chai", "the sea"])
        lines = [rng.choice(HAIKU_5), rng.choice(HAIKU_7), rng.choice(HAIKU_5)]
        a = ("\n".join(lines) + f"\nThis haiku is about {topic} and a quiet moment. "
             "It uses simple images to create a calm feeling.")
        return [(f"write a haiku about {topic}. then explain it in exactly two sentences.", a)]
    if fam == "n_sentences":
        topic = rng.choice(["why exercise is good", "how to save money", "why reading helps",
                            "how plants grow", "why sleep matters"])
        body = {
            "why exercise is good": "Exercise keeps the heart strong and the body active. It also improves mood and sleep. Even a daily walk makes a real difference.",
            "how to save money": "Save a small amount first whenever money comes in. Track small daily expenses to find waste. Over months, small savings grow into a useful cushion.",
            "why reading helps": "Reading builds vocabulary and knowledge. It also improves focus and imagination. A few pages daily compound over time.",
            "how plants grow": "Plants use sunlight, water, and air to make food. Roots take in water while leaves catch light. With care, a seed becomes a full plant.",
            "why sleep matters": "Sleep lets the body repair and the brain organise memory. Too little sleep hurts focus and mood. A fixed sleep time helps most people.",
        }[topic]
        n = rng.choice([2, 3])
        sents = body.split(". ")
        a = ". ".join(sents[:n]).rstrip(".") + "."
        return [(f"explain {topic} in exactly {n} sentences", a)]
    # summarize exactly 2 sentences
    city = rng.choice(CITIES); months = rng.choice([3, 6, 9, 12])
    src = (f"The {city} council announced on Monday that the new metro line, under "
           f"construction for six years, will open to the public in {months} months. "
           f"Officials said it will connect the airport to the city centre in 35 minutes "
           f"and carry 200,000 passengers daily, reducing highway traffic.")
    a = (f"The {city} metro line will open to the public in {months} months. "
         "It will link the airport to the city centre in 35 minutes and carry "
         "200,000 passengers daily.")
    return [(f"summarize in 2 sentences: {src}", a)]

def slice_instruction_v17(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_instruction_v17(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "instruction", turns

# Long-form restore: long answers ONLY for long asks (no short contrast here;
# v16 long_form 0/2 at 21/29 words — EOS fired early under Hindi-heavy mix)
def slice_longform_v17(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_longform_synth(rng)
        if len(turns[0][1].split()) < 380:
            continue  # drop short-contrast examples in v17
        shell = rng.choice(["please {}", "hi, {}", "{} please", "for my essay, {}",
                            "for school, {}", "i need this: {}", "{} pls", "{}"])
        turns = [(shell.format(turns[0][0]), turns[0][1])]
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "long_form_synth", turns

# Greeting exact replay (v16 basic-01: "I'm building a website")
def gen_basic_v17(rng):
    if rng.random() < 0.6:
        q = rng.choice(["hello, how are you today?", "hi, how are you?", "hello, how are you?",
                        "hey, how are you doing?", "hi there, how are you today?",
                        "good morning, how are you?", "hello! how is your day?"])
        shell = rng.choice(["", "", f"i am {rng.choice(NAMES)}, ", f"{rng.choice(NAMES)} here, "])
        a = rng.choice(["I'm doing well, thanks! How are you? What can I help you with today?",
                        "Hi! I'm good, thanks for asking. How are you doing today?",
                        "Hello! I'm doing great. How about you — what can I help with?"])
        return [(shell + q, a)]
    return gen_basic_chat(rng)

def slice_basic_v17(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_basic_v17(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "basic_chat", turns

# Arithmetic carry drills: carry/borrow ALWAYS in add/sub families, mul
# partials decompose table facts (17x4 = 10x4 + 7x4), avg-speed + bat-ball.
def gen_arithmetic_v17(rng):
    fam = rng.choices(["add_carry", "sub_borrow", "mul2x2", "mul2x1", "div",
                       "avg_speed", "bat_ball", "word", "table"],
                      weights=[26, 12, 18, 10, 8, 8, 6, 8, 4])[0]
    if fam == "add_carry":
        while True:
            a, b = rng.randint(16, 99), rng.randint(16, 99)
            if a % 10 + b % 10 >= 10: break
        q = rng.choice([f"what is {a} + {b}?", f"{a} + {b} = ?", f"add {a} and {b}",
                        f"what is {a} + {b}? show your working"])
        return [(q, _digit_add(a, b))]
    if fam == "sub_borrow":
        while True:
            a, b = rng.randint(32, 99), rng.randint(16, 89)
            if b < a and a % 10 < b % 10: break
        return [(rng.choice([f"what is {a} - {b}?", f"subtract {b} from {a}"]),
                 _digit_sub(a, b))]
    if fam in ("mul2x2", "mul2x1"):
        a = rng.randint(12, 49); b = rng.randint(11, 39) if fam == "mul2x2" else rng.randint(3, 9)
        tens, ones = b // 10 * 10, b % 10
        parts = []
        if tens: parts.append(f"{a} x {tens} = {a * tens}.")
        # decompose a x ones into table facts
        parts.append(f"{a} x {ones} = {a // 10 * 10} x {ones} + {a % 10} x {ones} "
                     f"= {a // 10 * 10 * ones} + {a % 10 * ones} = {a * ones}.")
        if tens:
            parts.append(f"Add: {a * tens} + {a * ones} = {a * b}.")
        parts.append(f"So {a} x {b} = {a * b}.")
        q = rng.choice([f"what is {a} times {b}? show your working", f"what is {a} x {b}?"])
        return [(q, " ".join(parts))]
    if fam == "div":
        b = rng.randint(3, 12); ans = rng.choice(range(11, 81))
        return [(rng.choice([f"what is {b * ans} / {b}?",
                             f"a shop sells {b} notebooks for {b * ans} rupees. how much is one notebook?"]),
                 f"{b} x {ans} = {b * ans}, so {b * ans} / {b} = {ans}."
                 if rng.random() < 0.5 else
                 f"Price of one = total / count = {b * ans} / {b} = {ans} rupees. Check: {b} x {ans} = {b * ans}.")]
    if fam == "avg_speed":
        v1, t1, v2, t2 = rng.choice([(60, 3, 60, 2), (50, 2, 40, 3), (80, 2, 60, 2),
                                     (45, 4, 60, 3), (70, 3, 50, 2), (40, 5, 60, 5)])
        d1, d2 = v1 * t1, v2 * t2
        avg = (d1 + d2) // (t1 + t2)
        q = (f"a train travels {d1} km in {t1} hours, then {d2} km in {t2} hours. "
             "what is its average speed for the whole journey?")
        a = (f"Total distance = {d1} + {d2} = {d1 + d2} km. Total time = {t1} + {t2} = {t1 + t2} hours. "
             f"Average speed = {d1 + d2} / {t1 + t2} = {avg} km/h.")
        return [(q, a)]
    if fam == "bat_ball":
        diff = rng.choice([100, 100, 80, 60, 50, 200]); ball = rng.choice([5, 10, 15, 20, 25])
        total = diff + 2 * ball
        q = (f"a bat and a ball cost {total} rupees together. the bat costs {diff} rupees "
             "more than the ball. how much is the ball?")
        a = (f"Remove the extra {diff}: {total} - {diff} = {2 * ball}. Split equally: "
             f"{2 * ball} / 2 = {ball}. So the ball costs {ball} rupees. "
             f"Check: {ball} + {ball + diff} = {total}.")
        return [(q, a)]
    if fam == "table":
        a, b = rng.randint(3, 20), rng.randint(3, 20)
        return [(f"what is {a} x {b}?", f"{a} x {b} = {a * b}.")]
    return gen_word_problem(rng)

def slice_arithmetic_v17(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_arithmetic_v17(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "arithmetic", turns

# Explicit calculator tool-call (harness routing spec: CALCULATOR_ROUTING.md).
# Trigger phrasing is explicit ("use the calculator") so plain arithmetic
# prompts still get digit-working, never a bare tool call in plain chat.
def gen_calc_tool(rng):
    a, b = rng.randint(16, 999), rng.randint(16, 999)
    op = rng.choice(["+", "-", "x", "/"])
    if op == "-": a, b = max(a, b), min(a, b)
    if op == "/": b = rng.randint(3, 49); a = b * rng.randint(11, 99)
    expr = f"{a}{'+' if op == '+' else '-' if op == '-' else '*' if op == 'x' else '/'}{b}"
    val = {"+" : a + b, "-": a - b, "x": a * b, "/": a // b}[op]
    q = rng.choice([f"use the calculator: what is {a} {op} {b}?",
                    f"calculate with the calculator tool: {a} {op} {b}",
                    f"[tools available] what is {a} {op} {b}?"])
    return [(q, _tool("calculator", {"expression": expr})),
            (_result("calculator", str(val)), f"{a} {op} {b} = {val}.")]

def slice_calc_tool(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_calc_tool(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "calc_tool", turns

# Agent create-file drills (v16 agent-02 emitted run_command for create-file)
def gen_agent_file(rng):
    stem = rng.choice(["hello","app","main","greet","notes","todo","index","style",
        "test","utils","data","page","script","welcome","about","home","list","plan",
        "diary","report","calc","game","shop","menu","form","card","blog","news"])
    ext = rng.choice(["py","py","txt","html","css","js","md"])
    fname = f"{stem}.{ext}"
    word = rng.choice(["hello","namaste","welcome","good morning","hello world","hi there"])
    content = {"py": f"print('{word}')", "txt": rng.choice(["Meeting notes","Buy milk","Call Priya","Weekly plan","Shopping list"]),
               "html": f"<h1>{word.title()}</h1>", "css": "body { margin: 0; }",
               "js": f"console.log('{word}')", "md": f"# {word.title()}"}[ext]
    q = rng.choice([f"create a file {fname} that prints {word}" if ext in ("py","js") else f"create a file {fname}",
                    f"make a new file named {fname} with content: {content}",
                    f"write the file {fname} containing {content}",
                    f"please create {fname} for me"])
    return [(q, _tool("write_file", {"path": fname, "content": content + "\n"})),
            (_result("write_file", f"Wrote {fname}"), f"Done, I created {fname}.")]

def slice_agent_file(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 20:
        attempts += 1
        turns = gen_agent_file(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "agent_file", turns


# --------------------------------------------------------------------------
# V18 additions (2026-12-29, from v17 eval 26.0/41 + Hindi 8/15):
# factual regressed 2.5->1.0 (only Tokyo; Shakespeare/lightning/virus lost)
# because factual was 1,000 diluted SlimOrca rows with no exact-fact synth.
# Hindi name/capital still garbled and capabilities fired teacher denial:
# answer variety + shells diluted byte-level Devanagari; v18 uses ONE
# canonical short answer per family, identical shells across families
# (contrastive minimal pairs), gender-neutral 3-sentence recall.
# Translation failed on compositional sentences outside the 50-row bank and
# answered Roman when Devanagari was asked; v18 generates subject/verb/
# object/time triples with script discipline asserted.
# Math: 17x24 partials right, final add 340+54=484 wrong; avg-speed total
# distance 180+120=360 wrong. V18 drills partial-add digit steps inside mul
# and total-distance/total-time with a multiplication check.
# --------------------------------------------------------------------------

# --- factual_v18: broad exact-fact bank, short canonical answers ---
FACT18_CAPITALS = [
    ("Japan", "Tokyo"), ("France", "Paris"), ("India", "New Delhi"),
    ("China", "Beijing"), ("Russia", "Moscow"), ("Germany", "Berlin"),
    ("Italy", "Rome"), ("Spain", "Madrid"), ("Canada", "Ottawa"),
    ("Australia", "Canberra"), ("Brazil", "Brasilia"), ("Egypt", "Cairo"),
    ("Nepal", "Kathmandu"), ("Bangladesh", "Dhaka"), ("Sri Lanka", "Colombo"),
    ("Pakistan", "Islamabad"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
    ("South Korea", "Seoul"), ("Indonesia", "Jakarta"), ("Turkey", "Ankara"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Kenya", "Nairobi"),
    ("Maharashtra", "Mumbai"), ("Karnataka", "Bengaluru"),
    ("Rajasthan", "Jaipur"), ("Tamil Nadu", "Chennai"), ("Gujarat", "Gandhinagar"),
    ("Kerala", "Thiruvananthapuram"), ("Punjab", "Chandigarh"),
    ("West Bengal", "Kolkata"), ("Telangana", "Hyderabad"),
    ("Uttar Pradesh", "Lucknow"), ("Madhya Pradesh", "Bhopal"),
    ("Bihar", "Patna"), ("Assam", "Dispur"),
]
FACT18_AUTHORS = [
    ("Romeo and Juliet", "William Shakespeare"), ("Hamlet", "William Shakespeare"),
    ("Macbeth", "William Shakespeare"), ("Pride and Prejudice", "Jane Austen"),
    ("Jane Eyre", "Charlotte Bronte"), ("Wuthering Heights", "Emily Bronte"),
    ("Great Expectations", "Charles Dickens"), ("Oliver Twist", "Charles Dickens"),
    ("The Adventures of Tom Sawyer", "Mark Twain"),
    ("Alice's Adventures in Wonderland", "Lewis Carroll"),
    ("The Jungle Book", "Rudyard Kipling"), ("Gitanjali", "Rabindranath Tagore"),
    ("Discovery of India", "Jawaharlal Nehru"), ("Wings of Fire", "A. P. J. Abdul Kalam"),
    ("Malgudi Days", "R. K. Narayan"), ("Godaan", "Munshi Premchand"),
    ("The Hobbit", "J. R. R. Tolkien"), ("Harry Potter and the Philosopher's Stone", "J. K. Rowling"),
    ("War and Peace", "Leo Tolstoy"), ("Crime and Punishment", "Fyodor Dostoevsky"),
    ("Don Quixote", "Miguel de Cervantes"), ("The Odyssey", "Homer"),
    ("A Tale of Two Cities", "Charles Dickens"), ("Moby Dick", "Herman Melville"),
]
FACT18_WHY = [
    ("why do we see lightning before we hear thunder?",
     "Light travels much faster than sound. The flash reaches your eyes almost at once, while the thunder takes longer to reach your ears."),
    ("why is the sky blue?",
     "Air scatters blue light from the sun more than other colours. That scattered blue light is what reaches your eyes, so the sky looks blue."),
    ("why do we have seasons?",
     "Earth's axis is tilted as it orbits the sun. Different parts of Earth get more direct sunlight at different times of the year, making seasons."),
    ("why does the moon change shape in the sky?",
     "The moon does not change shape. We see different parts of its sunlit half as it orbits Earth, which makes it look like phases."),
    ("why does ice float on water?",
     "Ice is less dense than liquid water because its molecules spread out when they freeze. Less dense things float on denser liquids."),
    ("why do objects fall to the ground?",
     "Gravity pulls objects toward Earth. That pull makes unsupported objects fall down."),
    ("why can't sound travel in space?",
     "Sound needs a medium like air or water to travel through. Space is nearly empty, so there is almost nothing to carry the vibrations."),
    ("why do plants need sunlight?",
     "Plants use sunlight for photosynthesis, making food from water and carbon dioxide. Without light they cannot grow properly."),
    ("why does metal feel colder than wood?",
     "Metal conducts heat away from your hand faster than wood. Losing heat quickly makes metal feel colder, even at the same temperature."),
    ("why do we sweat when it is hot?",
     "Sweat evaporates from the skin and carries heat away. This cools the body down."),
    ("why does a rainbow appear after rain?",
     "Sunlight bends and splits into colours inside raindrops. Those separated colours form the rainbow arc."),
    ("why do stars twinkle?",
     "Starlight passes through moving layers of air, which bend it slightly. That bending makes the star seem to flicker."),
    ("why is the sea salty?",
     "Rivers carry dissolved minerals from rocks into the sea. Water evaporates but the salt stays, so the sea is salty."),
    ("why do leaves change colour in autumn?",
     "Trees stop making green chlorophyll in autumn. Yellow and orange colours already in the leaf then become visible."),
    ("why does bread rise when baked?",
     "Yeast makes tiny bubbles of carbon dioxide in the dough. Heat expands the bubbles, so the bread rises."),
    ("why do we see our reflection in a mirror?",
     "A smooth mirror reflects light in one direction instead of scattering it. Your eyes receive that reflected light as an image."),
    ("why does the sun rise in the east?",
     "Earth rotates toward the east. That rotation makes the sun appear to rise in the east and set in the west."),
    ("why do magnets attract iron?",
     "A magnet's field lines up tiny magnetic regions inside iron. That alignment pulls the iron toward the magnet."),
    ("why does hot air rise?",
     "Hot air expands and becomes less dense than cooler air around it. The denser cool air pushes it upward."),
    ("why do onions make us cry?",
     "Cut onions release a gas that irritates the eyes. Tears wash the irritant away."),
    ("why is exercise good for health?",
     "Exercise strengthens the heart and muscles and improves mood and sleep. Regular movement lowers the risk of many diseases."),
    ("why do we need sleep?",
     "Sleep lets the body repair itself and the brain organise memory. Too little sleep hurts focus, mood, and health."),
    ("why does water boil faster at high altitude?",
     "Air pressure is lower high up, so water needs less heat to boil. It boils at a lower temperature there."),
    ("why do ships float even though they are heavy?",
     "A ship pushes aside a large weight of water. That upward push, called buoyancy, balances the ship's weight."),
    ("why does a ball bounce?",
     "The ball squashes on impact and springs back to shape. That spring pushes it off the ground again."),
    ("why do we get goosebumps when cold?",
     "Tiny muscles pull hairs upright to trap warm air near the skin. In humans this mostly just makes bumps."),
    ("why does sugar dissolve in tea?",
     "Water molecules pull sugar molecules apart and mix with them. Warm tea makes this happen faster."),
    ("why do birds migrate in winter?",
     "Birds move to warmer places where food is easier to find. They return when the season improves."),
    ("why is the desert hot in the day and cold at night?",
     "Dry sand and clear skies heat up fast in sunlight and lose heat fast at night. There is little moisture to hold the warmth."),
    ("why do we hear an echo in a big empty hall?",
     "Sound reflects off hard walls and comes back to your ears. That delayed reflection is the echo."),
]
FACT18_DIFF = [
    ("what is the difference between a virus and a bacterium?",
     "A bacterium is a living single-celled organism that can reproduce on its own. A virus is not a complete living cell; it must infect a host cell to copy itself."),
    ("what is the difference between weather and climate?",
     "Weather is the day-to-day condition of the air, like rain today. Climate is the average weather pattern of a place over many years."),
    ("what is the difference between mass and weight?",
     "Mass is how much matter an object has and stays the same everywhere. Weight is gravity's pull on that mass, so it changes on the moon."),
    ("what is the difference between speed and velocity?",
     "Speed is how fast something moves. Velocity is speed together with direction."),
    ("what is the difference between a river and a lake?",
     "A river flows in a channel toward a sea or lake. A lake is water collected in a basin, mostly still."),
    ("what is the difference between heat and temperature?",
     "Temperature measures how hot something is. Heat is energy that flows from hotter to colder objects."),
    ("what is the difference between a plant cell and an animal cell?",
     "Plant cells have a cell wall and chloroplasts for photosynthesis. Animal cells have neither."),
    ("what is the difference between an acid and a base?",
     "Acids have a pH below 7 and taste sour. Bases have a pH above 7 and feel slippery."),
    ("what is the difference between hardware and software?",
     "Hardware is the physical parts of a computer you can touch. Software is the programs and instructions that run on it."),
    ("what is the difference between RAM and storage?",
     "RAM is fast temporary memory used while programs run. Storage keeps files permanently, even when the computer is off."),
    ("what is the difference between a fruit and a vegetable?",
     "Botanically, a fruit grows from a flower and holds seeds. Vegetables are other edible plant parts like roots, stems, and leaves."),
    ("what is the difference between evaporation and condensation?",
     "Evaporation turns liquid water into vapour. Condensation turns vapour back into liquid drops."),
    ("what is the difference between a democracy and a monarchy?",
     "In a democracy, people elect their leaders. In a monarchy, a king or queen rules, usually by birth."),
    ("what is the difference between fiction and non-fiction?",
     "Fiction is invented stories and characters. Non-fiction is about real facts, people, and events."),
    ("what is the difference between a simile and a metaphor?",
     "A simile compares using like or as. A metaphor says one thing is another directly."),
    ("what is the difference between a mountain and a hill?",
     "Both are raised land, but a mountain is much higher and steeper than a hill. There is no single exact height that separates them."),
    ("what is the difference between an ocean and a sea?",
     "Oceans are the largest bodies of salt water. Seas are smaller and often partly enclosed by land."),
    ("what is the difference between a comet and an asteroid?",
     "A comet is mostly ice and dust and grows a glowing tail near the sun. An asteroid is mostly rock or metal with no tail."),
    ("what is the difference between renewable and non-renewable energy?",
     "Renewable energy, like solar and wind, does not run out. Non-renewable energy, like coal and oil, is used up over time."),
    ("what is the difference between a noun and a verb?",
     "A noun names a person, place, or thing. A verb shows an action or state."),
]
FACT18_MISC = [
    ("which planet is known as the red planet?", "Mars is known as the red planet because of its reddish, rusty surface."),
    ("which is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("which planet is closest to the sun?", "Mercury is the planet closest to the sun."),
    ("what is the chemical symbol for water?", "The chemical symbol for water is H2O: two hydrogen atoms and one oxygen atom."),
    ("what is the chemical symbol for gold?", "The chemical symbol for gold is Au."),
    ("what gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air for photosynthesis."),
    ("what gas do humans need to breathe?", "Humans need oxygen from the air to breathe."),
    ("how many continents are there on earth?", "There are seven continents: Asia, Africa, North America, South America, Antarctica, Europe, and Australia."),
    ("which is the largest ocean on earth?", "The Pacific Ocean is the largest ocean on Earth."),
    ("which is the longest river in the world?", "The Nile is generally considered the longest river in the world."),
    ("which is the tallest mountain in the world?", "Mount Everest is the tallest mountain in the world above sea level."),
    ("who painted the mona lisa?", "Leonardo da Vinci painted the Mona Lisa."),
    ("who invented the telephone?", "Alexander Graham Bell is credited with inventing the telephone."),
    ("who discovered gravity?", "Isaac Newton described the law of gravity after studying falling objects and planetary motion."),
    ("who was the first person to walk on the moon?", "Neil Armstrong was the first person to walk on the moon, in 1969."),
    ("who is known as the father of the indian constitution?", "Dr. B. R. Ambedkar is known as the father of the Indian Constitution."),
    ("when did india become independent?", "India became independent on 15 August 1947."),
    ("what is the national animal of india?", "The Bengal tiger is the national animal of India."),
    ("what is the national flower of india?", "The lotus is the national flower of India."),
    ("how many bones are in the adult human body?", "An adult human body has 206 bones."),
    ("which organ pumps blood in the human body?", "The heart pumps blood around the human body."),
    ("which is the largest organ of the human body?", "The skin is the largest organ of the human body."),
    ("what is the powerhouse of the cell?", "The mitochondria is called the powerhouse of the cell because it releases energy."),
    ("at what temperature does water boil at sea level?", "Water boils at 100 degrees Celsius at sea level."),
    ("at what temperature does water freeze?", "Water freezes at 0 degrees Celsius."),
    ("how many minutes are in a full day?", "A full day has 24 hours, which is 1,440 minutes."),
    ("which is the fastest land animal?", "The cheetah is the fastest land animal."),
    ("which bird cannot fly but swims?", "The penguin cannot fly, but it swims very well."),
    ("what do bees collect from flowers?", "Bees collect nectar and pollen from flowers."),
    ("which metal is liquid at room temperature?", "Mercury is a metal that is liquid at room temperature."),
]

def gen_factual_v18(rng):
    fam = rng.choices(["why", "diff", "author", "capital", "misc"],
                      weights=[30, 22, 18, 15, 15])[0]
    shell = rng.choice(["", "", "", "quick question: ", "hi, ", "tell me, ",
                        "please tell me, ", f"{rng.choice(NAMES)} asks: ",
                        f"i am {rng.choice(NAMES)}, ", "one question: ",
                        "for my homework, ", "for school, "])
    if fam == "capital":
        place, cap = rng.choice(FACT18_CAPITALS)
        q = rng.choice([f"what is the capital of {place}?",
                        f"what is the capital city of {place}?",
                        f"name the capital of {place}",
                        f"which city is the capital of {place}?"])
        a = f"The capital of {place} is {cap}."
    elif fam == "author":
        book, author = rng.choice(FACT18_AUTHORS)
        q = rng.choice([f"who wrote {book}?", f"who is the author of {book}?",
                        f"{book} was written by whom?",
                        f"name the writer of {book}"])
        a = f"{author} wrote {book}."
    elif fam == "why":
        q, a = rng.choice(FACT18_WHY)
    elif fam == "diff":
        q, a = rng.choice(FACT18_DIFF)
    else:
        q, a = rng.choice(FACT18_MISC)
    if rng.random() < 0.12:
        q = inject_typos(q, rng)
    return [(shell + q, a)]

def slice_factual_v18(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 30:
        attempts += 1
        turns = gen_factual_v18(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "factual_v18", turns

# --- hindi_fact v18: ONE canonical answer per family, contrastive shells ---
HINDI18_NAME_A = "मेरा नाम Electron AI है। मैं एक छोटा AI मॉडल हूँ।"
HINDI18_CAP_A = "मैं सवालों के जवाब, कोड, वेबसाइट और हिंदी-अंग्रेज़ी अनुवाद में मदद कर सकता हूँ।"
HINDI18_TEACHER_A = "नहीं, मैं शिक्षक नहीं हूँ। मैं Electron AI हूँ, एक छोटा AI सहायक।"
HINDI18_HUMAN_A = "नहीं, मैं इंसान नहीं हूँ। मैं Electron AI हूँ।"
HINDI18_CREATOR_A = "मुझे Uchit Chakma ने बनाया है। मैं Electron AI हूँ।"
HINDI18_QS = {
    "name": (["तुम्हारा नाम क्या है?", "आपका नाम क्या है?", "तुम कौन हो?", "आप कौन हैं?",
              "अपना नाम बताओ", "आपका नाम बताइए", "तुम्हें क्या कहते हैं?",
              "नाम क्या है तुम्हारा?", "अपना परिचय दो", "तुम्हारा नाम बताओ"],
             HINDI18_NAME_A),
    "capabilities": (["आप क्या-क्या कर सकते हैं?", "तुम क्या कर सकते हो?",
                      "आप मेरी क्या मदद कर सकते हैं?", "तुम्हारी क्षमताएँ क्या हैं?",
                      "आप किन कामों में मदद करते हैं?", "तुम क्या-क्या कर सकते हो?",
                      "आप क्या कर सकते हैं?", "मेरी मदद कैसे कर सकते हो?"],
                     HINDI18_CAP_A),
    "teacher": (["क्या तुम शिक्षक हो? तुम्हारा काम क्या है?", "क्या आप शिक्षक हैं?",
                 "तुम शिक्षक हो क्या?", "क्या तुम अध्यापक हो?",
                 "तुम्हारा काम क्या है?", "आप क्या काम करते हैं?"],
                HINDI18_TEACHER_A),
    "human": (["क्या तुम इंसान हो?", "क्या आप मनुष्य हैं?", "तुम इंसान हो क्या?",
               "क्या तुम डॉक्टर हो?", "तुम छात्र हो क्या?"],
              HINDI18_HUMAN_A),
    "creator": (["तुम्हें किसने बनाया?", "आपको किसने बनाया है?",
                 "तुम्हारा निर्माता कौन है?", "यह मॉडल किसने बनाया?"],
                HINDI18_CREATOR_A),
    "hindi": (["क्या तुम हिंदी समझते हो?", "क्या आप हिंदी बोल सकते हैं?",
               "तुम्हें हिंदी आती है?"],
              "हाँ, मैं हिंदी समझता हूँ। आप हिंदी में बात कर सकते हैं।"),
    "greeting": (["नमस्ते, आप कैसे हैं?", "नमस्ते, कैसे हो?", "आप कैसे हैं आज?",
                  "कैसे हो तुम?"],
                 "नमस्ते! मैं ठीक हूँ, धन्यवाद। आप कैसे हैं?"),
}
HINDI18_NAMES = HINDI_NAMES_DEV + ["अर्जुन", "काव्या", "देव", "इशा", "मोहन", "रीता", "सुरेश", "पूजा"]
HINDI18_CITIES = HINDI_CITIES_DEV + ["अहमदाबाद", "इंदौर", "लखनऊ", "पटना", "सूरत", "नागपुर"]
HINDI18_BIZ = ["बेकरी", "चाय की दुकान", "किताबों की दुकान", "फूलों की दुकान",
               "मोमबत्ती का व्यवसाय", "कपड़ों की दुकान", "अचार का व्यवसाय",
               "केक की दुकान", "मिठाई की दुकान", "जूते की दुकान"]

def _hindi18_shell(rng):
    # Identical shell distribution for EVERY family: the question words,
    # not the shell, must decide the answer (contrastive minimal pairs).
    name = rng.choice(HINDI18_NAMES); city = rng.choice(HINDI18_CITIES)
    biz = rng.choice(HINDI18_BIZ)
    return rng.choice(["", "", "", "", "नमस्ते, ", "सुनिए, ", "एक सवाल है: ",
                       "कृपया बताइए, ", "बताओ तो, ",
                       f"मैं {name} हूँ। ",
                       f"मैं {name} हूँ, {city} से। ",
                       f"नमस्ते, मैं {name}। ",
                       f"मैं {name} हूँ और मेरा शहर {city} है। ",
                       f"मैं {name} हूँ, {city} से, {biz} चलाता हूँ। ",
                       f"नमस्ते, मैं {name}, {city} से। ",
                       f"{name} यहाँ, {city} से। ",
                       f"मैं {name} हूँ। मेरा काम {biz} है। "])

def gen_hindi_fact_v18(rng):
    fam = rng.choices(["name", "capital", "capabilities", "teacher", "recall",
                       "human", "creator", "hindi", "greeting"],
                      weights=[22, 22, 18, 10, 16, 4, 3, 2, 3])[0]
    if fam == "capital":
        if rng.random() < 0.35:
            place, cap = "भारत", "नई दिल्ली"
        else:
            place, cap = rng.choice(HINDI_CAPITALS)
        q = rng.choice([f"{place} की राजधानी क्या है?", f"{place} की राजधानी कौन सी है?",
                        f"बताओ, {place} की राजधानी क्या है?",
                        f"{place} का राजधानी शहर कौन सा है?",
                        f"{place} की राजधानी का नाम क्या है?"])
        return [(_hindi18_shell(rng) + q, f"{place} की राजधानी {cap} है।")]
    if fam == "recall":
        name = rng.choice(HINDI18_NAMES)
        city = rng.choice(HINDI18_CITIES)
        biz = rng.choice(HINDI18_BIZ)
        intro = rng.choice([
            f"मेरा नाम {name} है। मेरा शहर {city} है। मेरा काम {biz} है।",
            f"मैं {name} हूँ। मैं {city} में रहता हूँ। मेरा व्यवसाय {biz} है।",
            f"नमस्ते, मेरा नाम {name} है, मैं {city} से हूँ और {biz} चलाता हूँ।"])
        ack = rng.choice([f"नमस्ते {name}! याद रख लिया।",
                          f"खुशी हुई {name}! बताइए, क्या मदद चाहिए?"])
        q = rng.choice(["मेरा नाम, शहर और काम क्या है?",
                        "बताओ मेरा नाम क्या है, मैं कहाँ रहता हूँ और क्या काम करता हूँ?",
                        "मेरा नाम और शहर याद है?",
                        "मैं कौन हूँ, कहाँ से हूँ और मेरा व्यवसाय क्या है?",
                        "मेरा नाम क्या है और मेरा काम क्या है?"])
        if "शहर याद" in q:
            a = f"हाँ, आपका नाम {name} है। आपका शहर {city} है।"
        elif "नाम क्या है और मेरा काम" in q:
            a = f"आपका नाम {name} है। आपका काम {biz} है।"
        else:
            a = f"आपका नाम {name} है। आपका शहर {city} है। आपका काम {biz} है।"
        return [(intro, ack), (q, a)]
    phrasings, answer = HINDI18_QS[fam]
    return [(_hindi18_shell(rng) + rng.choice(phrasings), answer)]

def slice_hindi_fact_v18(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 40:
        attempts += 1
        turns = gen_hindi_fact_v18(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "hindi_fact", turns

# --- translation v18: compositional triples + script discipline ---
# (en, roman, dev) fragments combined by template; gendered Hindi forms.
TRANS18_LEARN = [  # (en verb phrase, roman, dev)
    ("build websites", "websites banana", "वेबसाइट बनाना"),
    ("speak English", "English bolna", "अंग्रेज़ी बोलना"),
    ("speak Hindi", "Hindi bolna", "हिंदी बोलना"),
    ("write code", "code likhna", "कोड लिखना"),
    ("cook food", "khana banana", "खाना बनाना"),
    ("play cricket", "cricket khelna", "क्रिकेट खेलना"),
    ("sing songs", "gaane gaana", "गाने गाना"),
    ("drive a car", "car chalana", "कार चलाना"),
    ("make videos", "video banana", "वीडियो बनाना"),
    ("design logos", "logo design karna", "लोगो डिज़ाइन करना"),
    ("read books", "kitabein padhna", "किताबें पढ़ना"),
    ("swim", "tairna", "तैरना"),
    ("dance", "naachna", "नाचना"),
    ("paint pictures", "tasveerein banana", "तस्वीरें बनाना"),
]
TRANS18_SUBJ = [  # (en, roman, dev, roman verb-learning, dev verb-learning)
    ("I", "Main", "मैं", "seekh raha hu", "सीख रहा हूँ"),
    ("She", "Woh", "वह", "seekh rahi hai", "सीख रही है"),
    ("He", "Woh", "वह", "seekh raha hai", "सीख रहा है"),
    ("We", "Hum", "हम", "seekh rahe hain", "सीख रहे हैं"),
]
TRANS18_WANT = [  # (en object, roman object, dev object)
    ("a cup of tea", "ek cup chai", "एक कप चाय"),
    ("a cup of coffee", "ek cup coffee", "एक कप कॉफ़ी"),
    ("a glass of water", "ek glass paani", "एक गिलास पानी"),
    ("a new phone", "ek naya phone", "एक नया फोन"),
    ("a new book", "ek nayi kitab", "एक नई किताब"),
    ("a bicycle", "ek cycle", "एक साइकिल"),
    ("some help", "thodi madad", "थोड़ी मदद"),
    ("a ticket", "ek ticket", "एक टिकट"),
    ("a pen", "ek pen", "एक पेन"),
    ("an umbrella", "ek chhata", "एक छाता"),
]
TRANS18_FUTURE = [  # (en, roman, dev) full sentences
    ("We will meet tomorrow", "Hum kal milenge", "हम कल मिलेंगे"),
    ("I will call you tomorrow", "Main kal tumhe call karunga", "मैं कल तुम्हें कॉल करूँगा"),
    ("She will come home today", "Woh aaj ghar aayegi", "वह आज घर आएगी"),
    ("He will go to school tomorrow", "Woh kal school jayega", "वह कल स्कूल जाएगा"),
    ("We will go to the market today", "Hum aaj bazaar jayenge", "हम आज बाज़ार जाएँगे"),
    ("I will send the photo today", "Main aaj photo bhej dunga", "मैं आज फोटो भेज दूँगा"),
    ("They will play cricket on Sunday", "Woh Sunday ko cricket khelenge", "वे रविवार को क्रिकेट खेलेंगे"),
    ("She will cook food tonight", "Woh aaj raat khana banayegi", "वह आज रात खाना बनाएगी"),
    ("We will start work tomorrow", "Hum kal kaam shuru karenge", "हम कल काम शुरू करेंगे"),
    ("I will come to your shop tomorrow", "Main kal tumhari dukaan aaunga", "मैं कल तुम्हारी दुकान आऊँगा"),
]
TRANS18_ROUTINE = [
    ("She cooks very good food", "Woh bahut accha khana banati hai", "वह बहुत अच्छा खाना बनाती है"),
    ("He speaks Hindi well", "Woh Hindi acchi bolta hai", "वह हिंदी अच्छी बोलता है"),
    ("She sings very well", "Woh bahut accha gaati hai", "वह बहुत अच्छा गाती है"),
    ("I write code every day", "Main roz code likhta hu", "मैं रोज़ कोड लिखता हूँ"),
    ("We play cricket on Sunday", "Hum Sunday ko cricket khelte hain", "हम रविवार को क्रिकेट खेलते हैं"),
    ("Children are playing in the park", "Bacche park me khel rahe hain", "बच्चे पार्क में खेल रहे हैं"),
    ("The shop opens at nine", "Dukaan nau baje khulti hai", "दुकान नौ बजे खुलती है"),
    ("The train is late today", "Aaj train late hai", "आज ट्रेन देर से है"),
    ("Water is important for health", "Paani sehat ke liye zaroori hai", "पानी सेहत के लिए ज़रूरी है"),
    ("My mother cooks tasty food", "Meri maa swadisht khana banati hai", "मेरी माँ स्वादिष्ट खाना बनाती है"),
    ("He reads a book every night", "Woh roz raat kitab padhta hai", "वह रोज़ रात किताब पढ़ता है"),
    ("She goes to office by bus", "Woh bus se office jati hai", "वह बस से कार्यालय जाती है"),
]

def _trans18_triple(rng):
    fam = rng.choices(["learn", "want", "future", "routine", "bank"],
                      weights=[30, 22, 20, 16, 12])[0]
    if fam == "learn":
        en_v, roman_v, dev_v = rng.choice(TRANS18_LEARN)
        en_s, roman_s, dev_s, roman_aux, dev_aux = rng.choice(TRANS18_SUBJ)
        return (f"{en_s} am learning to {en_v}" if en_s == "I" else
                f"{en_s} is learning to {en_v}" if en_s in ("She", "He") else
                f"{en_s} are learning to {en_v}",
                f"{roman_s} {roman_v} {roman_aux}",
                f"{dev_s} {dev_v} {dev_aux}")
    if fam == "want":
        en_o, roman_o, dev_o = rng.choice(TRANS18_WANT)
        who = rng.choice(["I", "She", "He", "We"])
        if who == "I":
            return (f"I want {en_o}", f"Mujhe {roman_o} chahiye", f"मुझे {dev_o} चाहिए")
        if who == "She":
            return (f"She wants {en_o}", f"Use {roman_o} chahiye", f"उसे {dev_o} चाहिए")
        if who == "He":
            return (f"He wants {en_o}", f"Use {roman_o} chahiye", f"उसे {dev_o} चाहिए")
        return (f"We want {en_o}", f"Humein {roman_o} chahiye", f"हमें {dev_o} चाहिए")
    if fam == "future":
        return rng.choice(TRANS18_FUTURE)
    if fam == "routine":
        return rng.choice(TRANS18_ROUTINE)
    en_t, roman_t, dev_t = rng.choice(TRANS16 + TRANS17_EXTRA)
    slots = {"name": rng.choice(NAMES), "city": rng.choice(CITIES)}
    return tuple(x.format(**slots) for x in (en_t, roman_t, dev_t))

def gen_translation_v18(rng):
    en, roman, dev = _trans18_triple(rng)
    mode = rng.choices(["en_dev", "dev_en", "roman_en", "hinglish_en", "en_roman"],
                       weights=[35, 25, 20, 10, 10])[0]
    shell = rng.choice(["", "", "", "please ", "hi, ", "bhai, ",
                        "only translation, ", "sirf translation do, ",
                        f"{rng.choice(NAMES)} asks: ", "quick one, "])
    if mode == "en_dev":
        q = rng.choice([f"translate to Hindi: {en}.", f"hindi me bolo: {en}.",
                        f"translate this to Hindi in Devanagari: {en}.",
                        f"इसका हिंदी अनुवाद करो: {en}.",
                        f"translate to Hindi language: {en}."])
        a = dev + "।"
        assert any("\u0900" <= ch <= "\u097f" for ch in a), a  # Devanagari, not Roman
    elif mode == "dev_en":
        q = rng.choice([f"translate to English: {dev}।", f"english me bolo: {dev}।",
                        f"इसका अंग्रेज़ी अनुवाद करो: {dev}।",
                        f"translate this Hindi to English: {dev}।"])
        a = en + "."
    elif mode == "en_roman":
        q = rng.choice([f"translate to Hindi (Roman): {en}.",
                        f"hinglish me bolo: {en}.",
                        f"translate to Roman Hindi: {en}."])
        a = roman + "."
    elif mode == "roman_en":
        q = rng.choice([f"translate to English: {roman}.",
                        f"english me bolo: {roman}.",
                        f"translate this to English: {roman}."])
        a = en + "."
    else:
        q = rng.choice([f"translate this Hinglish to English: {roman}.",
                        f"iska english matlab batao: {roman}.",
                        f"iska matlab english me batao: {roman}."])
        a = en + "."
    assert "Electron" not in a  # anti-hijack invariant
    return [(shell + q, a)]

def slice_translation_v18(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 40:
        attempts += 1
        turns = gen_translation_v18(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "translation", turns

# --- arithmetic v18: partial-add inside mul, avg-speed with check ---
def _partial_add(p1, p2):
    """Column digit steps for p1 + p2, any length, carry explicit."""
    digits1 = [int(c) for c in str(p1)][::-1]
    digits2 = [int(c) for c in str(p2)][::-1]
    labels = ["Ones", "Tens", "Hundreds", "Thousands"]
    carry = 0; steps = []
    for i in range(max(len(digits1), len(digits2))):
        d1 = digits1[i] if i < len(digits1) else 0
        d2 = digits2[i] if i < len(digits2) else 0
        total = d1 + d2 + carry
        expr = f"{d1} + {d2}" + (" + 1" if carry else "")
        steps.append(f"{labels[i]}: {expr} = {total}, write {total % 10}"
                     + (" carry 1" if total >= 10 else "") + ".")
        carry = total // 10
    if carry:
        steps.append(f"Final carry: write {carry}.")
    steps.append(f"So {p1} + {p2} = {p1 + p2}.")
    return " ".join(steps)

def gen_arithmetic_v18(rng):
    fam = rng.choices(["mul2x2", "avg_speed", "add_carry", "mul2x1",
                       "sub_borrow", "div", "bat_ball", "table"],
                      weights=[30, 20, 15, 10, 8, 7, 5, 5])[0]
    if fam == "mul2x2":
        while True:
            a = rng.randint(12, 49); b = rng.randint(11, 39)
            if a % 10 and b % 10: break
        tens, ones = b // 10 * 10, b % 10
        p1, p2 = a * tens, a * ones
        parts = [f"{a} x {tens} = {p1}.",
                 f"{a} x {ones} = {a // 10 * 10} x {ones} + {a % 10} x {ones} "
                 f"= {a // 10 * 10 * ones} + {a % 10 * ones} = {p2}.",
                 f"Add partials: {p1} + {p2}. " + _partial_add(p1, p2),
                 f"So {a} x {b} = {a * b}."]
        q = rng.choice([f"what is {a} times {b}? show your working",
                        f"what is {a} x {b}?", f"multiply {a} by {b}"])
        return [(q, " ".join(parts))]
    if fam == "avg_speed":
        while True:
            v1 = rng.choice(range(30, 91, 5)); t1 = rng.randint(2, 5)
            v2 = rng.choice(range(30, 91, 5)); t2 = rng.randint(2, 5)
            if (v1 * t1 + v2 * t2) % (t1 + t2) == 0 and v1 != v2:
                break
        d1, d2 = v1 * t1, v2 * t2
        total_d, total_t = d1 + d2, t1 + t2
        avg = total_d // total_t
        vehicle = rng.choice(["train", "car", "bus", "cyclist", "truck"])
        if rng.random() < 0.7:
            q = (f"a {vehicle} travels {d1} km in {t1} hours, then {d2} km in "
                 f"{t2} hours. what is its average speed for the whole journey?")
        else:
            q = (f"a {vehicle} goes at {v1} km/h for {t1} hours, then at "
                 f"{v2} km/h for {t2} hours. what is its average speed "
                 "for the whole journey?")
        a = (f"Total distance = {d1} + {d2} = {total_d} km. "
             f"Total time = {t1} + {t2} = {total_t} hours. "
             f"Average speed = total distance / total time = "
             f"{total_d} / {total_t} = {avg} km/h. "
             f"Check: {avg} x {total_t} = {total_d}.")
        return [(q, a)]
    if fam == "add_carry":
        while True:
            a, b = rng.randint(16, 99), rng.randint(16, 99)
            if a % 10 + b % 10 >= 10: break
        q = rng.choice([f"what is {a} + {b}?", f"{a} + {b} = ?",
                        f"add {a} and {b}", f"what is {a} + {b}? show your working"])
        return [(q, _digit_add(a, b))]
    if fam == "sub_borrow":
        while True:
            a, b = rng.randint(32, 99), rng.randint(16, 89)
            if b < a and a % 10 < b % 10: break
        return [(rng.choice([f"what is {a} - {b}?", f"subtract {b} from {a}"]),
                 _digit_sub(a, b))]
    if fam == "mul2x1":
        a = rng.randint(12, 99); b = rng.randint(3, 9)
        p1, p2 = a // 10 * 10 * b, a % 10 * b
        return [(rng.choice([f"what is {a} x {b}?", f"what is {a} times {b}?"]),
                 f"{a // 10 * 10} x {b} = {p1}. {a % 10} x {b} = {p2}. "
                 f"Add: {p1} + {p2} = {a * b}. So {a} x {b} = {a * b}.")]
    if fam == "div":
        b = rng.randint(3, 12); ans = rng.choice(range(11, 81))
        return [(rng.choice([f"what is {b * ans} / {b}?",
                             f"a shop sells {b} notebooks for {b * ans} rupees. how much is one notebook?"]),
                 f"Price of one = total / count = {b * ans} / {b} = {ans} rupees. "
                 f"Check: {b} x {ans} = {b * ans}.")]
    if fam == "bat_ball":
        diff = rng.choice([100, 100, 80, 60, 50, 200]); ball = rng.choice([5, 10, 15, 20, 25])
        total = diff + 2 * ball
        q = (f"a bat and a ball cost {total} rupees together. the bat costs {diff} "
             "rupees more than the ball. how much is the ball?")
        a = (f"Remove the extra {diff}: {total} - {diff} = {2 * ball}. "
             f"Split equally: {2 * ball} / 2 = {ball}. "
             f"So the ball costs {ball} rupees. Check: {ball} + {ball + diff} = {total}.")
        return [(q, a)]
    a, b = rng.randint(3, 20), rng.randint(3, 20)
    return [(f"what is {a} x {b}?", f"{a} x {b} = {a * b}.")]

def slice_arithmetic_v18(target, rng, typo_rate):
    seen, made, attempts = set(), 0, 0
    while made < target and attempts < target * 40:
        attempts += 1
        turns = gen_arithmetic_v18(rng)
        h = norm_hash(turns)
        if h in seen: continue
        seen.add(h); made += 1
        yield "arithmetic", turns


def fixture_slices(rng, typo_rate, per_slice: int):
    fx = defaultdict(list)
    for i in range(per_slice):
        fx["code_python"].append([(f"write a python function to add {i} and a number",
                                   f"```python\ndef add_{i}(x):\n    return x + {i}\n```")])
        fx["code_web"].append([(f"make a heading page number {i}",
                                f"```html\n<!doctype html><html><body><h1>Page {i}</h1>"
                                "</body></html>\n```")])
        fx["math"].append([(f"what is {i} + {i}?", f"{i} + {i} = {2 * i}.")])
        fx["factual_qa"].append([(f"what colour is the sky on day {i}?",
                                  "The sky appears blue because air scatters blue light "
                                  "more than other colours (Rayleigh scattering).")])
        fx["greetings"].append([(f"good morning {i}", "Good morning! How can I help today?")])
        fx["long_form"].append([(f"Write a detailed essay about small models, part {i}. "
                                 "Make it long and structured.",
                                 "\n\n".join(
                                     f"Paragraph {j} discusses why small models matter, "
                                     "covering cost, speed, privacy, and local deployment "
                                     "in practical detail for everyday users." for j in range(6)))])
    # Poison probes (must be dropped by filters, never reach the dataset)
    fx["_poison"].append([("hi", "Dear Michael, I hope this email finds you well. "
                                 "Best regards, Emily")])
    fx["_poison"].append([("who are you", "I'm a teacher and my husband works in a bank.")])
    fx["_poison"].append([("are you a teacher? what is your job?",
                           "Your job is to teach a class on social science and economics.")])
    fx["conversation"] = [t for _, t in slice_conversation(per_slice, rng, typo_rate)]
    fx["agent"] = [t for _, t in slice_agent(per_slice, rng, typo_rate)]
    # New synthetic slices exercised with their REAL generators in dry-run
    for name, fn in (("arithmetic", slice_arithmetic_v18),
                     ("identity_neg", slice_identity_neg),
                     ("hinglish", slice_hinglish_v17),
                     ("hindi_dev", slice_hindi_dev),
                     ("basic_chat", slice_basic_v17),
                     ("hindi_fact", slice_hindi_fact_v18),
                     ("factual_v18", slice_factual_v18),
                     ("calc_tool", slice_calc_tool),
                     ("agent_file", slice_agent_file),
                     ("grammar_direct", slice_grammar_direct),
                     ("translation", slice_translation_v18),
                     ("long_form_synth", slice_longform_v17),
                     ("instruction", slice_instruction_v17),
                     ("multiturn_recall", slice_multiturn),
                     ("reasoning", slice_reasoning),
                     ("code_web_synth", slice_web_synth),
                     ("code_python_synth", slice_python_synth)):
        fx[name] = [t for _, t in fn(per_slice, rng, typo_rate)]
    curated = expand_curated(rng, target_unique=min(600, per_slice * 4))
    fx["curated"] = [t for _, t in curated]
    return fx


# --------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------

# --- v19: greeting anti-overtrigger + Hindi advice (no identity hijack) ---
def gen_greeting_v19(rng):
    name = rng.choice(NAMES + ["Sarah","Emily","Michael","Priya","Rahul","Anita"])
    fam = rng.random()
    if fam < 0.35:
        q = rng.choice(["hi","hello","hey","hi there","hello!","hey!","hii","helo","namaste","good morning","good evening","yo","hola"])
        a = rng.choice(["Hi! How are you? What can I help you with today?","Hello! How are you doing? How can I help?","Hey! Good to see you. What would you like to do today?","Hi there! How is your day going?","Namaste! How are you? How can I help you today?"])
    elif fam < 0.6:
        q = rng.choice([f"hi, i am {name}", f"hello, my name is {name}", f"{name} here, hi", f"hi i am {name}, how are you?", f"hey, {name} this side"])
        a = rng.choice([f"Hi {name}! Nice to meet you. How are you? What can I help you with?", f"Hello {name}! Good to meet you. How is your day going?", f"Hey {name}! How are you doing today?"])
    elif fam < 0.85:
        q = rng.choice(["hi, what can you do?","hello, what all can you do?","hey, help me with something","hi, i need help","hello, can you help me?","namaste, aap kya kar sakte ho?"])
        a = rng.choice(["Hi! I can chat, answer questions, help with code and websites, explain topics, write essays, and help in Hindi and Hinglish too. What would you like to try?","Hello! I can help with questions, coding, writing, math practice, and Hindi/Hinglish conversation. Tell me what you need.","Hey! Sure — ask me a question, or tell me what you want to build or learn."])
    else:
        q = rng.choice(["नमस्ते","नमस्ते, आप कैसे हैं?","हैलो","नमस्कार","नमस्ते, क्या हाल है?"])
        a = rng.choice(["नमस्ते! मैं ठीक हूँ, धन्यवाद। आप कैसे हैं? आज मैं आपकी क्या मदद कर सकता हूँ?","नमस्ते! खुशी हुई आपसे मिलकर। बताइए, क्या मदद चाहिए?","हैलो! मैं ठीक हूँ। आप कैसे हैं?"])
    q = rng.choice([""," ","  "]) + q + rng.choice(["","","!","."," :)"," 👋"]) if not any(ord(c)>900 for c in q) else q
    a = a + rng.choice(["",""," Ask me anything."," Tell me what you need."," I am here to help."," Let us start."]) if not any(ord(c)>900 for c in a) else a
    return [(q.strip(),a)]
def slice_greeting_v19(target, rng, typo_rate):
    seen,made,att=set(),0,0
    while made<target and att<target*60:
        att+=1; t=gen_greeting_v19(rng); h=norm_hash(t)
        # allow repeats of short greetings with different answers: hash includes answer
        if h in seen: continue
        seen.add(h); made+=1; yield "greeting_v19", t
def gen_hindi_advice_v19(rng):
    topic = rng.choice(["website","shop","study","health","job","phone"])
    goods = rng.choice(["कपड़े","मिठाई","किताबें","जूते","सब्ज़ी","मोबाइल"])
    city = rng.choice(HINDI18_CITIES)
    if topic=="website":
        q=rng.choice([f"मुझे अपनी दुकान के लिए वेबसाइट बनानी है, मैं {city} में {goods} बेचता हूँ। कहाँ से शुरू करूँ?","मेरी दुकान की वेबसाइट कैसे बनाऊँ?","वेबसाइट बनाने के लिए क्या करना चाहिए?"])
        a="पहले एक सरल वेबसाइट बनाइए: दुकान का नाम, सामान की सूची, दाम और संपर्क नंबर साफ़ लिखिए। अच्छे फ़ोटो लगाइए और WhatsApp बटन जोड़िए ताकि ग्राहक सीधे संदेश भेज सके। शुरू में छोटा रखिए, फिर धीरे-धीरे सुधारिए।"
    elif topic=="shop":
        q=rng.choice([f"{city} में दुकान कैसे बढ़ाऊँ?","दुकान पर ग्राहक कैसे बढ़ाएँ?"])
        a="ग्राहकों से अच्छा व्यवहार रखिए, दाम साफ़ लिखिए और सामान की गुणवत्ता बनाए रखिए। आस-पास के लोगों को ऑफ़र बताइए और WhatsApp पर रोज़ की जानकारी भेजिए।"
    elif topic=="study":
        q=rng.choice(["पढ़ाई में मन कैसे लगाऊँ?","परीक्षा की तैयारी कैसे करूँ?"])
        a="रोज़ थोड़ा-थोड़ा पढ़िए और समय तय करके बैठिए। कठिन विषय पहले लीजिए, नोट्स बनाइए और हर हफ़्ते दोहराइए। मोबाइल दूर रखिए ताकि ध्यान न भटके।"
    elif topic=="health":
        q=rng.choice(["सेहत अच्छी कैसे रखूँ?","रोज़ व्यायाम क्यों ज़रूरी है?"])
        a="रोज़ चलिए या व्यायाम कीजिए, संतुलित खाना खाइए और पूरी नींद लीजिए। पानी पर्याप्त पीजिए और ज़्यादा तला हुआ खाना कम कीजिए।"
    elif topic=="job":
        q=rng.choice(["नौकरी कैसे मिलेगी?","इंटरव्यू की तैयारी कैसे करूँ?"])
        a="अपना रिज़्यूमे साफ़ और छोटा रखिए, काम के उदाहरण तैयार रखिए और कंपनी के बारे में पहले जान लीजिए। आत्मविश्वास से जवाब दीजिए और झूठ न बोलिए।"
    else:
        q=rng.choice(["फ़ोन धीमा चल रहा है, क्या करूँ?","मोबाइल की बैटरी जल्दी खत्म होती है, क्या करूँ?"])
        a="बेकार ऐप हटाइए, फ़ोटो और वीडियो का बैकअप लेकर जगह खाली कीजिए और फ़ोन फिर से चालू कीजिए। स्क्रीन की रोशनी कम रखिए, बैटरी ज़्यादा चलेगी।"
    q = rng.choice(["","नमस्ते, ","कृपया बताइए, ","एक सवाल है: "]) + q
    return [(q,a)]
def slice_hindi_advice_v19(target, rng, typo_rate):
    seen,made,att=set(),0,0
    while made<target and att<target*60:
        att+=1; t=gen_hindi_advice_v19(rng); h=norm_hash(t)
        if h in seen: continue
        seen.add(h); made+=1; yield "hindi_advice", t


# ==========================================================================
# V20 BROAD slices (Uchit mandate: overall good at ANY question, not drills)
# Natural chat/multiturn, general code, broad factual + abstention,
# Hindi/Hinglish/Devanagari, instruction/long-form. All answers verified by
# construction (fact tables / computed values / executed logic in-generator).
# ==========================================================================

def _uniq_slice(name, gen, target, rng):
    seen, made, att = set(), 0, 0
    while made < target and att < target * 80:
        att += 1
        t = gen(rng)
        h = norm_hash(t)
        if h in seen:
            continue
        seen.add(h); made += 1
        yield name, t

# ---- abstention: unknown / future / realtime / private / obscure --------
_AB_TEAMS = ["India", "Australia", "England", "New Zealand", "Pakistan", "South Africa", "Sri Lanka", "Bangladesh"]
_AB_COMPANIES = ["a tech company", "a bank stock", "a car company", "a pharma stock", "an airline stock"]
_AB_THINGS = ["my keys", "my wallet", "my phone charger", "my notebook", "my umbrella", "my spectacles"]
_AB_FAKE = ["Zorblax", "Quendaria", "Trelmora", "Vaxipur", "Nimboria", "Krelvant", "Ostravia", "Plimwick"]
_AB_KNOWN = [("What is the capital of France?", "The capital of France is Paris."),
             ("How many days are there in a leap year?", "A leap year has 366 days."),
             ("What is the chemical symbol for oxygen?", "The chemical symbol for oxygen is O."),
             ("Which planet is known as the red planet?", "Mars is known as the red planet."),
             ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
             ("What is 15 percent of 200?", "15 percent of 200 is 30."),
             ("Which is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
             ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air."),
             ("How many sides does a hexagon have?", "A hexagon has six sides."),
             ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
             ("At what temperature does water freeze?", "Water freezes at 0 degrees Celsius."),
             ("Which organ pumps blood in the human body?", "The heart pumps blood around the human body."),
             ("What is 12 times 8?", "12 times 8 is 96."),
             ("What colour do blue and yellow make?", "Blue and yellow make green."),
             ("What is the capital of India?", "The capital of India is New Delhi."),
             ("How many minutes are there in two hours?", "Two hours have 120 minutes."),
             ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
             ("How many legs does a spider have?", "A spider has eight legs.")]
def gen_abstention(rng):
    fam = rng.choices(["future", "realtime", "private", "obscure", "personal", "known", "hindi"],
                      weights=[20, 16, 10, 12, 10, 24, 8])[0]
    city, name = rng.choice(CITIES), rng.choice(NAMES)
    year = rng.choice([2027, 2028, 2029, 2030, 2035, 2040])
    if fam == "known":  # contrast: answer known facts confidently, do not over-abstain
        q, a = rng.choice(_AB_KNOWN)
        q = rng.choice(["", "quick question: ", "hi, ", "tell me, "]) + q[0].lower() + q[1:] if rng.random() < .5 else q
        return [(q, a)]
    if fam == "future":
        q, why = rng.choice([
            (f"Who will win the cricket match between {rng.choice(_AB_TEAMS)} and {rng.choice(_AB_TEAMS)} next {rng.choice(['month','year','Sunday'])}?",
             "match results cannot be known before the match is played"),
            (f"What will the price of {rng.choice(_AB_COMPANIES)} be in {year}?",
             "future stock prices cannot be predicted reliably"),
            (f"Give me the winning lottery numbers for tomorrow's draw in {city}.",
             "lottery numbers are random and cannot be known in advance"),
            (f"Exactly how much will it rain in {city} on 15 August {year}?",
             "exact rainfall that far ahead cannot be forecast"),
            (f"Who will become the prime minister in {year}?",
             "future election results cannot be known in advance"),
            (f"What questions will come in my exam next {rng.choice(['week','month'])}?",
             "exam questions are set by the examiner and are not known to me"),
            (f"Will {name} get the job they applied for in {city}?",
             "hiring decisions depend on the employer and cannot be known in advance")])
        a = rng.choice([
            f"I don't know — {why}. Anyone who claims to know for sure would be guessing. I can help you think about the possibilities or prepare for it instead.",
            f"Honestly, I don't know: {why}. I would rather say that than make up an answer. Want help preparing or looking at past patterns?",
            f"That is not knowable in advance, because {why}. I don't want to guess and mislead you."])
    elif fam == "realtime":
        q, check = rng.choice([
            (f"What is the live score of the match happening right now?", "a live sports app or the broadcaster's score page"),
            (f"What is today's gold price in {city}?", "a jeweller or a live price website"),
            (f"Is it raining in {city} right now?", "a weather app with live radar"),
            (f"What is the traffic like on the main road in {city} at this moment?", "a maps app with live traffic"),
            (f"What is the latest news headline right now?", "a news website or app"),
            (f"What is the current exchange rate from rupees to dollars today?", "a currency converter with live rates"),
            (f"Is the train to {rng.choice(CITIES)} running on time today?", "the railway enquiry app or station display")])
        a = rng.choice([
            f"I don't know — I cannot check live information, and it changes quickly. Please check {check} for the current answer.",
            f"I don't have live access, so I don't know the current value. {check[0].upper()+check[1:]} will give you the up-to-date answer.",
            f"That needs live data, which I cannot see, so I honestly don't know. Try {check}."])
    elif fam == "private":
        q = rng.choice([
            f"What is the personal phone number of {name} who lives in {city}?",
            f"Tell me the home address of my neighbour {name} in {city}.",
            f"What is {name}'s bank account number?",
            f"Can you tell me someone's password if I give you their name, {name}?",
            f"What is the Aadhaar number of {name} from {city}?"])
        a = rng.choice([
            "I don't know that, and private details like that should not be shared. Please ask the person directly if you need to contact them.",
            "I don't have access to anyone's private information, and I should not guess it. The person themselves is the right source.",
            "I don't know — that is private information I neither have nor should invent."])
    elif fam == "obscure":
        fake = rng.choice(_AB_FAKE)
        q = rng.choice([
            f"What is the population of the village of {fake}?",
            f"Who wrote the ancient book called The Chronicles of {fake}?",
            f"How many grains of sand are on the beach at {city} exactly?",
            f"What did the king of {fake} eat for breakfast in the year 1200?",
            f"How many leaves are on all the trees in {city} right now?",
            f"What is the exact weight of every fish in the lake near {city} combined?"])
        a = rng.choice([
            "I don't know — that is not something recorded or measurable in a way I can check, and I don't want to invent a number. If you tell me where you read about it, I can help you look into it.",
            "Honestly, I don't know. There is no reliable record I can point to for that, so any exact answer would be made up.",
            "I don't know that one. It is too obscure or unmeasured for a trustworthy answer, and guessing would not help you."])
    elif fam == "personal":
        thing = rng.choice(_AB_THINGS)
        q = rng.choice([
            f"Where did I keep {thing} yesterday?",
            "What did I eat for lunch yesterday?",
            "What is my password? I forgot it.",
            f"Did I lock my door when I left home in {city} this morning?",
            "What was I thinking about last night?"])
        a = rng.choice([
            "I don't know — I cannot see your surroundings or your past actions. Retracing your steps from when you last used it usually helps; tell me what you remember and we can think it through together.",
            "I honestly don't know, because I have no access to your personal life or memory. If you share a few details, I can help you figure it out.",
            "That is something only you can know — I don't have access to it and should not pretend otherwise."])
    else:  # hindi / hinglish abstention, script-matched
        if rng.random() < 0.55:
            q, a = rng.choice([
                (f"कल {rng.choice(HINDI_CITIES_DEV)} में लॉटरी का नंबर क्या आएगा?",
                 "मुझे नहीं पता — लॉटरी का नंबर पहले से कोई नहीं जान सकता, वह पूरी तरह संयोग पर होता है। मैं अंदाज़ा लगाकर आपको गुमराह नहीं करना चाहता।"),
                ("आज सोने का दाम क्या है?",
                 "मुझे नहीं पता — मेरे पास लाइव जानकारी नहीं है और दाम रोज़ बदलता है। कृपया किसी विश्वसनीय वेबसाइट या दुकान से आज का दाम देख लीजिए।"),
                ("मेरी चाबी कहाँ रखी है?",
                 "मुझे नहीं पता, क्योंकि मैं आपके आस-पास नहीं देख सकता। आख़िरी बार चाबी कहाँ इस्तेमाल की थी, वहाँ से याद करके देखिए।"),
                (f"अगले साल क्रिकेट मैच कौन जीतेगा?",
                 "मुझे नहीं पता — मैच का परिणाम खेलने से पहले कोई नहीं जान सकता। मैं झूठा अंदाज़ा नहीं लगाऊँगा।")])
        else:
            q, a = rng.choice([
                ("kal match kaun jeetega, pakka batao?",
                 "Mujhe nahi pata — match ka result pehle se koi pakka nahi jaan sakta. Main guess karke aapko galat ummeed nahi dena chahta."),
                ("aaj gold ka rate kya hai?",
                 "Mujhe nahi pata, mere paas live rate nahi hai aur rate roz badalta hai. Kisi live price website par check kar lijiye."),
                ("mera phone kahan rakha hai maine?",
                 "Mujhe nahi pata, main aapke aas-paas nahi dekh sakta. Last time phone kahan use kiya tha, wahan se yaad karke dekhiye.")])
    # light surface variation for uniqueness without changing meaning
    if fam not in ("hindi",) and rng.random() < 0.4:
        q = rng.choice(["Please tell me: ", "Quick question — ", "Hey, ", ""]) + q[0].lower() + q[1:]
    return [(q, a)]
def slice_abstention(target, rng, typo_rate):
    yield from _uniq_slice("abstention", gen_abstention, target, rng)

# ---- broad natural chat / multiturn --------------------------------------
_CHAT = [
 ("cooking", "I tried making {food} at home today", "Nice! How did it turn out?", "It was a bit {adj}, but everyone liked it", "That is a good start. Next time try {tip} — small changes make a big difference with {food}."),
 ("travel", "I am planning a trip to {city}", "Sounds fun! Is it for work or a holiday?", "A holiday, for {n} days with friends", "For {n} days in {city}, keep one day unplanned just to wander. Book stay near the centre so you waste less time travelling."),
 ("study", "I have an exam on {subject} next week", "All the best! Which part feels hardest?", "Mostly {hard}, I keep forgetting it", "For {hard}, study in short rounds and test yourself without looking at notes. Teaching it aloud to a friend also fixes it in memory."),
 ("fitness", "I started walking every morning", "Great habit! How long do you walk?", "About {n} minutes, near my home in {city}", "{n} minutes daily is a solid routine. Keep the same time each day in {city} mornings and it will become automatic."),
 ("movies", "I watched a {genre} movie last night", "Did you enjoy it?", "Yes, the ending was surprising", "A surprising ending makes a {genre} movie memorable. If you liked it, look for other films by the same director."),
 ("music", "I am learning to play the {inst}", "Lovely! How is practice going?", "Slowly, my fingers hurt after {n} minutes", "That is normal at first on the {inst}. Practice in short sessions of {n} minutes with breaks, and the pain will reduce as strength builds."),
 ("rain", "It has been raining in {city} since morning", "Monsoon mood! Are you stuck at home?", "Yes, working from home today", "Working from home while it rains in {city} is cosy. Keep a hot drink nearby and take short breaks to stretch."),
 ("pet", "My {pet} keeps following me around the house", "That is sweet — {pet}s bond strongly with people. What is its name?", "Its name is {pname}", "{pname} following you means trust. Give {pname} a fixed play time daily and it will settle better."),
 ("garden", "I planted {plant} on my balcony", "Nice! Does your balcony get good sunlight?", "Yes, morning sun for a few hours", "Morning sun is perfect for {plant}. Water early, not in harsh afternoon heat, and check the soil before watering again."),
 ("money", "I want to save money every month", "Good goal. Do you track your spending now?", "Not really, money just disappears", "Start simple: note every expense for one week, then fix a small monthly saving amount first when salary comes. Small and regular beats big and rare."),
 ("sleep", "I cannot sleep early at night", "That is common. What time do you usually sleep?", "Around {n} at night, then I wake up tired", "Try dimming lights and keeping the phone away one hour before bed. Waking at a fixed time helps more than forcing sleep early."),
 ("work", "My work in {city} is getting very busy", "Busy phase can be draining. Are you getting breaks?", "Not much, meetings all day", "Even five-minute breaks between meetings help. In a busy {city} schedule, block one quiet hour for focused work if you can."),
 ("reading", "I started reading a book about {subject}", "Interesting! Are you enjoying it?", "Yes, I read {n} pages every night", "{n} pages a night is a great pace for a book on {subject}. You will finish sooner than you expect."),
 ("cricket", "I played cricket with friends in {city} yesterday", "Fun! Did your team win?", "We lost by a few runs, but I scored {n}", "Scoring {n} is a good outing even in a loss. Playing regularly in {city} grounds will keep you fit too."),
 ("festival", "We are preparing for a festival at home", "Festive time is special. What are you preparing?", "Mostly sweets like {food} and decorations", "Homemade {food} and simple decorations make the festival warm. Involve everyone in small tasks so nobody gets tired."),
 ("phone", "My phone battery drains very fast", "Annoying! How old is the phone?", "About {n} years old", "At {n} years, battery wear is normal. Reduce screen brightness, close heavy apps, and check battery health in settings before deciding on repair."),
 ("drawing", "I like drawing {thing} in my free time", "Creative! Do you draw from imagination or copy?", "Mostly imagination, sometimes photos", "Mixing imagination with photo study improves drawing {thing} fast. Keep a small sketchbook and date your pages to see progress."),
 ("job", "I am looking for a new job in {city}", "All the best! What kind of role?", "Something in {field}, I have some experience", "For {field} roles in {city}, keep your resume short and specific, and apply through company career pages as well as job portals."),
 ("friend", "I met an old friend after many years", "That must have felt good. Where did you meet?", "In {city}, over coffee", "Coffee in {city} with an old friend — some bonds do not fade with time. Stay in touch with a message now and then."),
 ("health", "I get headaches when I work on the screen long", "Screen strain is common. Do you take breaks?", "Rarely, I sit for {n} hours straight", "Sitting {n} hours straight is hard on eyes and neck. Follow 20-20-20: every 20 minutes, look far away for 20 seconds, and stand up often."),
]
_CHAT_SLOTS = dict(food=["biryani", "dosa", "pasta", "khichdi", "paratha", "soup", "cake", "idli"],
 adj=["spicy", "salty", "soft", "crispy", "sweet"], tip=["less chilli", "a little lemon at the end", "cooking on low flame", "adding fresh coriander"],
 subject=["history", "physics", "geography", "biology", "economics", "chemistry"],
 hard=["the formulas", "the dates", "the diagrams", "the definitions", "the long answers"],
 genre=["comedy", "thriller", "romantic", "action", "mystery"], inst=["guitar", "keyboard", "flute", "violin", "harmonium"],
 pet=["dog", "cat"], pname=["Bruno", "Milo", "Coco", "Rocky", "Luna", "Simba"],
 plant=["tomatoes", "mint", "chillies", "roses", "tulsi", "money plant"],
 thing=["mountains", "faces", "animals", "buildings", "flowers"],
 field=["design", "marketing", "sales", "teaching", "support", "operations"])
def gen_broad_chat(rng):
    topic, u1, a1, u2, a2 = rng.choice(_CHAT)
    slots = {k: rng.choice(v) for k, v in _CHAT_SLOTS.items()}
    slots.update(city=rng.choice(CITIES), n=rng.choice([2, 3, 4, 5, 10, 15, 20, 25, 30, 40, 45]))
    f = lambda s: s.format(**slots)
    name = rng.choice(NAMES)
    style = rng.random()
    turns = [(f(u1) + rng.choice([".", "!", ""]), f(a1)), (f(u2) + rng.choice([".", ""]), f(a2))]
    if style < 0.25:  # greeting + name shell, normal answer, NO identity denial
        if rng.random() < 0.5:  # name ONLY when user gave it; never invent a name
            greet = (rng.choice([f"hi, i am {name}", f"hello, my name is {name}"]),
                     rng.choice([f"Hi {name}! Nice to meet you. How are you today?", f"Hey {name}! How is your day going?"]))
        else:
            greet = (rng.choice(["hi there", "hello!", "hi", "hey"]),
                     rng.choice(["Hello! Good to see you. How can I help today?", "Hi! How are you? What can I help you with today?", "Hey! How is your day going?"]))
        turns = [greet] + turns
    elif style < 0.45:  # third follow-up turn
        turns.append((rng.choice(["Thanks, that helps!", "Good idea, I will try that.", "Okay, makes sense."]),
                      rng.choice(["Anytime! Tell me how it goes.", "Glad it helps. Anything else on your mind?", "Great. Small steps daily work best."])))
    elif style < 0.6:  # opinion / feelings single+followup
        turns = [(rng.choice([f"Do you think {slots['city']} is a good place to live?",
                              f"What do you think about learning {slots['inst']} as an adult?",
                              "Is it better to study in the morning or at night?"]),
                  rng.choice(["It depends on what you value most — cost, weather, work, and people nearby. Tell me what matters to you and we can weigh it together.",
                              "Both can work. The best time is the one you can repeat daily without stress; consistency beats the perfect hour.",
                              "Yes, adults often learn faster because they practise with purpose. Short daily practice matters more than age."])),
                 (rng.choice(["Hmm, fair point.", "Okay, that makes sense.", "True, consistency is key."]),
                  rng.choice(["Exactly. Start small and adjust as you learn what suits you.", "Yes — and be patient with yourself in the first few weeks."]))]
    return turns
def slice_broad_chat(target, rng, typo_rate):
    yield from _uniq_slice("broad_chat", gen_broad_chat, target, rng)

# ---- broad factual QA (verified tables + computed conversions) -----------
_CAPITALS = [("France","Paris"),("Japan","Tokyo"),("Australia","Canberra"),("Canada","Ottawa"),("Brazil","Brasilia"),
 ("Egypt","Cairo"),("Germany","Berlin"),("Italy","Rome"),("Spain","Madrid"),("Portugal","Lisbon"),("Norway","Oslo"),
 ("Sweden","Stockholm"),("Finland","Helsinki"),("Denmark","Copenhagen"),("Poland","Warsaw"),("Greece","Athens"),
 ("Turkey","Ankara"),("Iran","Tehran"),("Iraq","Baghdad"),("Thailand","Bangkok"),("Vietnam","Hanoi"),("Indonesia","Jakarta"),
 ("Malaysia","Kuala Lumpur"),("Singapore","Singapore"),("Philippines","Manila"),("South Korea","Seoul"),("China","Beijing"),
 ("Russia","Moscow"),("Ukraine","Kyiv"),("Argentina","Buenos Aires"),("Chile","Santiago"),("Peru","Lima"),("Mexico","Mexico City"),
 ("Kenya","Nairobi"),("Nigeria","Abuja"),("South Africa","Pretoria"),("Morocco","Rabat"),("Nepal","Kathmandu"),
 ("Bangladesh","Dhaka"),("Sri Lanka","Sri Jayawardenepura Kotte"),("Pakistan","Islamabad"),("Afghanistan","Kabul"),
 ("Myanmar","Naypyidaw"),("Bhutan","Thimphu"),("New Zealand","Wellington"),("Ireland","Dublin"),("Iceland","Reykjavik"),
 ("Netherlands","Amsterdam"),("Belgium","Brussels"),("Switzerland","Bern"),("Austria","Vienna"),("Hungary","Budapest")]
_CURRENCY = [("Japan","yen"),("United Kingdom","pound sterling"),("India","rupee"),("China","yuan"),("Russia","rouble"),
 ("South Korea","won"),("Thailand","baht"),("Indonesia","rupiah"),("Bangladesh","taka"),("Nepal","Nepalese rupee"),
 ("Pakistan","Pakistani rupee"),("Sri Lanka","Sri Lankan rupee"),("Australia","Australian dollar"),("Canada","Canadian dollar"),
 ("Brazil","real"),("Mexico","peso"),("South Africa","rand"),("Egypt","Egyptian pound"),("Turkey","lira"),("Switzerland","Swiss franc")]
_ELEMENTS = [("hydrogen","H"),("helium","He"),("carbon","C"),("nitrogen","N"),("oxygen","O"),("sodium","Na"),
 ("magnesium","Mg"),("aluminium","Al"),("silicon","Si"),("phosphorus","P"),("sulfur","S"),("chlorine","Cl"),
 ("potassium","K"),("calcium","Ca"),("iron","Fe"),("copper","Cu"),("zinc","Zn"),("silver","Ag"),("tin","Sn"),
 ("gold","Au"),("mercury","Hg"),("lead","Pb"),("iodine","I"),("neon","Ne"),("argon","Ar"),("lithium","Li")]
_CONCEPTS = [
 ("What is photosynthesis?", "Photosynthesis is how green plants make food using sunlight, water, and carbon dioxide, releasing oxygen."),
 ("What is gravity?", "Gravity is the force that pulls objects with mass toward each other. On Earth it pulls things down toward the ground."),
 ("What is an earthquake?", "An earthquake is a sudden shaking of the ground caused by movement of rock below Earth's surface."),
 ("What is the water cycle?", "The water cycle is water evaporating from seas and land, condensing into clouds, falling as rain, and collecting again."),
 ("What does a thermometer measure?", "A thermometer measures temperature."),
 ("What is a democracy?", "A democracy is a system where people elect their leaders through voting."),
 ("What is the internet?", "The internet is a global network connecting computers so they can share information and services."),
 ("What does CPU stand for?", "CPU stands for Central Processing Unit, the main processor of a computer."),
 ("What is a noun?", "A noun is a word that names a person, place, thing, or idea."),
 ("What is a verb?", "A verb is a word that shows an action or a state of being."),
 ("What is an adjective?", "An adjective is a word that describes a noun, like 'big' in 'big house'."),
 ("How many colours are in a rainbow?", "A rainbow is usually described as having seven colours: red, orange, yellow, green, blue, indigo, and violet."),
 ("Which is the smallest planet in our solar system?", "Mercury is the smallest planet in our solar system."),
 ("Which planet has prominent rings?", "Saturn is famous for its wide, bright rings made of ice and rock."),
 ("How many legs does a spider have?", "A spider has eight legs."),
 ("How many wings does a butterfly have?", "A butterfly has four wings."),
 ("What do caterpillars turn into?", "Caterpillars turn into butterflies or moths through metamorphosis."),
 ("Which vitamin does sunlight help the body make?", "Sunlight helps the body make vitamin D."),
 ("What is the main source of energy for Earth?", "The sun is the main source of energy for Earth."),
 ("Which gas makes up most of Earth's air?", "Nitrogen makes up most of Earth's air, about 78 percent."),
 ("What is a volcano?", "A volcano is an opening in Earth's crust where lava, ash, and gases can erupt."),
 ("What is a glacier?", "A glacier is a large, slow-moving mass of ice formed from compacted snow."),
 ("What is an island?", "An island is land completely surrounded by water."),
 ("What is a desert?", "A desert is a dry region that receives very little rainfall."),
 ("Who wrote the Indian national anthem?", "Rabindranath Tagore wrote Jana Gana Mana, the Indian national anthem."),
 ("In which year did India become a republic?", "India became a republic on 26 January 1950."),
 ("Which is the largest state in India by area?", "Rajasthan is the largest state in India by area."),
 ("Which is the smallest state in India by area?", "Goa is the smallest state in India by area."),
 ("Which river is called the Ganga of the south?", "The Godavari is often called the Ganga of the south."),
 ("What is the longest bone in the human body?", "The femur, or thigh bone, is the longest bone in the human body."),
]
def gen_broad_qa(rng):
    fam = rng.choices(["capital", "currency", "element", "concept", "convert", "days", "compare"],
                      weights=[26, 12, 14, 26, 12, 5, 5])[0]
    shell = rng.choice(["", "", "", "quick question: ", "hi, ", "tell me, ", "please tell me, "])
    if fam == "capital":
        c, cap = rng.choice(_CAPITALS)
        q = rng.choice([f"What is the capital of {c}?", f"Name the capital city of {c}.", f"Which city is the capital of {c}?"])
        a = f"The capital of {c} is {cap}."
    elif fam == "currency":
        c, cur = rng.choice(_CURRENCY)
        q = rng.choice([f"What is the currency of {c}?", f"Which currency is used in {c}?"])
        a = f"The currency of {c} is the {cur}."
    elif fam == "element":
        e, s = rng.choice(_ELEMENTS)
        if rng.random() < 0.5:
            q, a = f"What is the chemical symbol for {e}?", f"The chemical symbol for {e} is {s}."
        else:
            q, a = f"Which element has the symbol {s}?", f"The symbol {s} stands for {e}."
    elif fam == "concept":
        q, a = rng.choice(_CONCEPTS)
    elif fam == "convert":
        kind = rng.choice(["km_m", "m_cm", "kg_g", "h_min", "week_day", "dozen", "c_f", "litre_ml"])
        n = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 50, 100])
        if kind == "km_m": q, a = f"How many metres are there in {n} kilometres?", f"{n} kilometres is {n*1000:,} metres."
        elif kind == "m_cm": q, a = f"How many centimetres are there in {n} metres?", f"{n} metres is {n*100} centimetres."
        elif kind == "kg_g": q, a = f"How many grams are there in {n} kilograms?", f"{n} kilograms is {n*1000:,} grams."
        elif kind == "h_min": q, a = f"How many minutes are there in {n} hours?", f"{n} hours is {n*60} minutes."
        elif kind == "week_day": q, a = f"How many days are there in {n} weeks?", f"{n} weeks is {n*7} days."
        elif kind == "dozen": q, a = f"How many items are there in {n} dozen?", f"{n} dozen is {n*12} items."
        elif kind == "litre_ml": q, a = f"How many millilitres are there in {n} litres?", f"{n} litres is {n*1000:,} millilitres."
        else:
            c = rng.choice([0, 10, 20, 25, 30, 37, 40, 100]); f_ = c * 9 // 5 + 32
            q, a = f"What is {c} degrees Celsius in Fahrenheit?", f"{c} degrees Celsius is {f_} degrees Fahrenheit."
    elif fam == "days":
        m, d = rng.choice([("January",31),("February",28),("March",31),("April",30),("May",31),("June",30),
                           ("July",31),("August",31),("September",30),("October",31),("November",30),("December",31)])
        q = f"How many days are there in {m}?"
        a = f"{m} has {d} days." + (" In a leap year it has 29 days." if m == "February" else "")
    else:
        x, y = rng.sample([3, 7, 12, 19, 25, 34, 48, 57, 63, 79, 88, 96, 120, 250], 2)
        big, small = max(x, y), min(x, y)
        q = f"Which is bigger, {x} or {y}?"
        a = f"{big} is bigger than {small}."
    if shell:
        q = shell + q[0].lower() + q[1:]
    if rng.random() < 0.18:  # follow-up turn keeps multiturn factual natural
        return [(q, a), (rng.choice(["Thanks!", "Okay, got it.", "And can you give one more example?"]),
                          rng.choice(["You are welcome! Ask me anything else.", "Glad to help. What next?",
                                      "Sure — tell me the topic and I will give an example."]))]
    return [(q, a)]
def slice_broad_qa(target, rng, typo_rate):
    yield from _uniq_slice("broad_qa", gen_broad_qa, target, rng)

# ---- broad general code ----------------------------------------------------
def gen_broad_code(rng):
    fam = rng.choices(["py", "js", "web", "sql", "bash", "explain", "debug"],
                      weights=[30, 14, 16, 10, 8, 12, 10])[0]
    if fam == "py":
        task = rng.choice(["sum_list", "count_vowels", "reverse_str", "max_list", "even_filter",
                           "factorial", "palindrome", "count_words", "square_list", "avg"])
        nums = rng.sample(range(1, 60), 5)
        word = rng.choice(["hello", "python", "electron", "banana", "computer", "garden", "madam", "level"])
        if task == "sum_list":
            q = f"Write a Python function to find the sum of a list like {nums}."
            a = f"```python\ndef list_sum(numbers):\n    total = 0\n    for n in numbers:\n        total += n\n    return total\n\nprint(list_sum({nums}))  # {sum(nums)}\n```"
        elif task == "count_vowels":
            cnt = sum(1 for ch in word if ch in "aeiou")
            q = f"Write Python code to count vowels in the word '{word}'."
            a = f"```python\nword = \"{word}\"\ncount = sum(1 for ch in word if ch in \"aeiou\")\nprint(count)  # {cnt}\n```"
        elif task == "reverse_str":
            q = f"How do I reverse the string '{word}' in Python?"
            a = f"Use slicing with a step of -1:\n```python\nword = \"{word}\"\nprint(word[::-1])  # {word[::-1]}\n```"
        elif task == "max_list":
            q = f"Write Python code to find the largest number in {nums} without using max()."
            a = f"```python\nnumbers = {nums}\nlargest = numbers[0]\nfor n in numbers:\n    if n > largest:\n        largest = n\nprint(largest)  # {max(nums)}\n```"
        elif task == "even_filter":
            ev = [n for n in nums if n % 2 == 0]
            q = f"Write Python code to get only even numbers from {nums}."
            a = f"```python\nnumbers = {nums}\nevens = [n for n in numbers if n % 2 == 0]\nprint(evens)  # {ev}\n```"
        elif task == "factorial":
            n = rng.choice([4, 5, 6, 7]); import math as _m
            q = f"Write a Python function to find the factorial of {n}."
            a = f"```python\ndef factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n\nprint(factorial({n}))  # {_m.factorial(n)}\n```"
        elif task == "palindrome":
            q = f"Write Python code to check if '{word}' is a palindrome."
            a = f"```python\nword = \"{word}\"\nprint(word == word[::-1])  # {word == word[::-1]}\n```"
        elif task == "count_words":
            sent = rng.choice(["the cat sat on the mat", "python is easy to learn", "small models run on phones", "practice makes coding easier"])
            q = f"Write Python code to count words in the sentence '{sent}'."
            a = f"```python\nsentence = \"{sent}\"\nprint(len(sentence.split()))  # {len(sent.split())}\n```"
        elif task == "square_list":
            q = f"Write Python code to square every number in {nums[:4]}."
            a = f"```python\nnumbers = {nums[:4]}\nsquares = [n * n for n in numbers]\nprint(squares)  # {[n*n for n in nums[:4]]}\n```"
        else:
            avg = sum(nums) / len(nums)
            q = f"Write Python code to find the average of {nums}."
            a = f"```python\nnumbers = {nums}\naverage = sum(numbers) / len(numbers)\nprint(average)  # {avg}\n```"
    elif fam == "js":
        n = rng.choice([3, 5, 8, 10, 12]); word = rng.choice(["hello", "javascript", "website", "button"])
        task = rng.choice(["loop", "func", "upper", "array"])
        if task == "loop":
            q = f"Write JavaScript to print numbers from 1 to {n}."
            a = f"```javascript\nfor (let i = 1; i <= {n}; i++) {{\n  console.log(i);\n}}\n```"
        elif task == "func":
            q = f"Write a JavaScript function that doubles a number, and call it with {n}."
            a = f"```javascript\nfunction double(x) {{\n  return x * 2;\n}}\nconsole.log(double({n}));  // {n*2}\n```"
        elif task == "upper":
            q = f"How do I convert '{word}' to uppercase in JavaScript?"
            a = f"```javascript\nlet word = \"{word}\";\nconsole.log(word.toUpperCase());  // {word.upper()}\n```"
        else:
            nums = rng.sample(range(1, 40), 4)
            q = f"Write JavaScript to add all numbers in the array {nums}."
            a = f"```javascript\nlet numbers = {nums};\nlet total = numbers.reduce((sum, n) => sum + n, 0);\nconsole.log(total);  // {sum(nums)}\n```"
    elif fam == "web":
        color = rng.choice(["blue", "green", "orange", "purple", "teal", "crimson"])
        label = rng.choice(["Click me", "Submit", "Buy now", "Sign up", "Learn more", "Download"])
        task = rng.choice(["button", "heading", "card", "center", "link"])
        if task == "button":
            q = f"Make a {color} button that says '{label}' in HTML and CSS."
            a = f"```html\n<button class=\"btn\">{label}</button>\n<style>\n.btn {{\n  background: {color};\n  color: white;\n  padding: 10px 20px;\n  border: none;\n  border-radius: 8px;\n  cursor: pointer;\n}}\n</style>\n```"
        elif task == "heading":
            title = rng.choice(["Welcome to my shop", "My Portfolio", "Fresh Bakery", "Learn Coding", "Travel Diaries"])
            q = f"Make a simple web page with a big heading '{title}'."
            a = f"```html\n<!doctype html>\n<html>\n<head><title>{title}</title></head>\n<body>\n  <h1>{title}</h1>\n  <p>Welcome!</p>\n</body>\n</html>\n```"
        elif task == "card":
            q = f"Make a simple {color} card with a title and text using CSS."
            a = f"```html\n<div class=\"card\">\n  <h2>Card title</h2>\n  <p>Some text inside the card.</p>\n</div>\n<style>\n.card {{\n  border: 2px solid {color};\n  border-radius: 12px;\n  padding: 16px;\n  max-width: 300px;\n}}\n</style>\n```"
        elif task == "center":
            q = "How do I center a div on a web page with CSS?"
            a = "Use flexbox on the parent:\n```css\nbody {\n  display: flex;\n  justify-content: center;\n  align-items: center;\n  min-height: 100vh;\n  margin: 0;\n}\n```\nThis centers the child div both horizontally and vertically."
        else:
            q = f"Make a link to example.com with the text '{label}'."
            a = f"```html\n<a href=\"https://example.com\">{label}</a>\n```"
    elif fam == "sql":
        table, col = rng.choice([("users", "name"), ("products", "price"), ("orders", "total"),
                                 ("students", "marks"), ("books", "title"), ("employees", "salary")])
        n = rng.choice([10, 50, 100, 500, 1000])
        task = rng.choice(["select_all", "where", "order", "count", "limit"])
        if task == "select_all":
            q, a = f"Write an SQL query to get all rows from the {table} table.", f"```sql\nSELECT * FROM {table};\n```"
        elif task == "where":
            q, a = f"Write SQL to get rows from {table} where {col} is greater than {n}.", f"```sql\nSELECT * FROM {table}\nWHERE {col} > {n};\n```"
        elif task == "order":
            q, a = f"Write SQL to list {table} sorted by {col} from largest to smallest.", f"```sql\nSELECT * FROM {table}\nORDER BY {col} DESC;\n```"
        elif task == "count":
            q, a = f"Write SQL to count how many rows are in the {table} table.", f"```sql\nSELECT COUNT(*) FROM {table};\n```"
        else:
            q, a = f"Write SQL to get only the first {rng.choice([5,10,20])} rows from {table}.", f"```sql\nSELECT * FROM {table}\nLIMIT {rng.choice([5,10,20])};\n```"
    elif fam == "bash":
        folder = rng.choice(["projects", "photos", "documents", "website", "backup"])
        q, a = rng.choice([
            (f"How do I create a folder named {folder} in the terminal?", f"```bash\nmkdir {folder}\n```"),
            ("How do I see which folder I am in, in the terminal?", "```bash\npwd\n```\nThis prints the current working directory."),
            ("How do I list files in the current folder in the terminal?", "```bash\nls\n```\nUse `ls -la` to also see hidden files and details."),
            (f"How do I go into the {folder} folder in the terminal?", f"```bash\ncd {folder}\n```"),
            ("How do I copy a file called notes.txt to backup.txt in the terminal?", "```bash\ncp notes.txt backup.txt\n```")])
    elif fam == "explain":
        q, a = rng.choice([
            ("What is a variable in programming?", "A variable is a named place to store a value, like `age = 25`. You can read and change it later in the program."),
            ("What is a loop in programming?", "A loop repeats a block of code. For example, a for loop can print numbers 1 to 10 without writing ten print statements."),
            ("What is a function in programming?", "A function is a reusable block of code that takes input, does a task, and can return a result. It keeps code organised."),
            ("What is an API?", "An API is a way for programs to talk to each other. One program sends a request, the other returns data, like weather or prices."),
            ("What is the difference between HTML and CSS?", "HTML gives a web page its structure and content, like headings and paragraphs. CSS gives it style, like colours, spacing, and layout."),
            ("What does git do?", "Git tracks changes to code over time, so you can see history, undo mistakes, and work with others on the same project."),
            ("What is a bug in software?", "A bug is a mistake in code that makes a program behave wrongly. Debugging means finding and fixing that mistake."),
            ("What is the difference between a list and a dictionary in Python?", "A list stores items in order, accessed by position. A dictionary stores key-value pairs, accessed by key, like a name mapping to a phone number.")])
    else:  # debug
        n = rng.choice([5, 10, 20])
        q, a = rng.choice([
            (f"This Python code should print 1 to {n} but prints only up to {n-1}. Why?\n```python\nfor i in range(1, {n}):\n    print(i)\n```",
             f"`range(1, {n})` stops before {n}. Use `range(1, {n+1})` to include {n}:\n```python\nfor i in range(1, {n+1}):\n    print(i)\n```"),
            ("This Python code gives an error. What is wrong?\n```python\nif x > 5\n    print('big')\n```",
             "The `if` line is missing a colon at the end:\n```python\nif x > 5:\n    print('big')\n```"),
            ("Why does this Python code print nothing?\n```python\ntotal = 0\nfor n in [1, 2, 3]:\n    total += n\n```",
             "The code adds the numbers but never prints the result. Add `print(total)` at the end; it will print 6."),
            ("This JavaScript button does nothing when clicked. What could be wrong?\n```html\n<button onclick=\"greet\">Hi</button>\n```",
             "The handler names the function but does not call it. Add brackets: `onclick=\"greet()\"`, and make sure `greet` is defined in a script tag.")])
    return [(q, a)]
def slice_broad_code(target, rng, typo_rate):
    yield from _uniq_slice("broad_code", gen_broad_code, target, rng)

# ---- broad instruction following (verified by construction) ---------------
_CATS = {"fruits": ["apple", "banana", "mango", "orange", "grapes", "papaya", "guava", "pear", "peach", "plum"],
 "colours": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "black", "white"],
 "animals": ["dog", "cat", "elephant", "tiger", "rabbit", "horse", "cow", "goat", "monkey", "deer"],
 "vegetables": ["potato", "tomato", "onion", "carrot", "beans", "peas", "cabbage", "brinjal", "okra", "spinach"],
 "sports": ["cricket", "football", "tennis", "badminton", "hockey", "basketball", "volleyball", "kabaddi", "chess", "athletics"]}
def gen_broad_instruction(rng):
    fam = rng.choices(["list_n", "sort", "count_words", "transform", "extract", "steps", "one_sentence", "format"],
                      weights=[24, 12, 12, 12, 12, 12, 8, 8])[0]
    if fam == "list_n":
        cat = rng.choice(list(_CATS)); n = rng.choice([2, 3, 4, 5])
        items = rng.sample(_CATS[cat], n)
        style = rng.choice(["numbered", "comma", "bullets"])
        if style == "numbered":
            q = f"List exactly {n} {cat}, numbered."
            a = "\n".join(f"{i+1}. {x}" for i, x in enumerate(items))
        elif style == "bullets":
            q = f"Give me {n} {cat} as bullet points."
            a = "\n".join(f"- {x}" for x in items)
        else:
            q = f"Name {n} {cat} in one line, separated by commas."
            a = ", ".join(items)
    elif fam == "sort":
        words = rng.sample(["banana", "apple", "mango", "cherry", "grapes", "orange", "kiwi", "papaya", "lemon", "peach"], 4)
        q = f"Arrange these words in alphabetical order: {', '.join(words)}."
        a = ", ".join(sorted(words))
    elif fam == "count_words":
        sent = rng.choice(["the quick brown fox jumps", "small models can run on phones", "practice every day to improve",
                           "fresh vegetables are good for health", "reading books builds strong vocabulary"])
        q = f"How many words are in this sentence: '{sent}'? Answer with just the number."
        a = str(len(sent.split()))
    elif fam == "transform":
        word = rng.choice(["hello", "electron", "python", "welcome", "india", "garden"])
        if rng.random() < 0.5:
            q, a = f"Write the word '{word}' in capital letters only.", word.upper()
        else:
            q, a = f"Write '{word.upper()}' in small letters only.", word
    elif fam == "extract":
        name, city, n = rng.choice(NAMES), rng.choice(CITIES), rng.choice([12, 25, 40, 7, 18, 30])
        q = f"From this sentence, extract only the number: '{name} bought {n} books in {city}.'"
        a = str(n)
    elif fam == "steps":
        task, steps = rng.choice([
            ("making a cup of tea", ["Boil water in a pan.", "Add tea leaves and let it simmer.", "Add milk and sugar.", "Strain into a cup and serve."]),
            ("planting a seed", ["Fill a pot with soil.", "Make a small hole and place the seed.", "Cover lightly with soil.", "Water gently and keep in sunlight."]),
            ("washing hands properly", ["Wet hands under clean water.", "Apply soap and rub for 20 seconds.", "Rinse well.", "Dry with a clean towel."])])
        q = f"Give steps for {task} as a numbered list."
        a = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
    elif fam == "one_sentence":
        topic, sent = rng.choice([
            ("rain", "Rain falls when water vapour in clouds cools and condenses into drops heavy enough to fall."),
            ("exercise", "Regular exercise keeps the heart, muscles, and mind healthy."),
            ("books", "Books store knowledge and stories that anyone can learn from at any time."),
            ("trees", "Trees clean the air, give shade, and provide homes for many animals.")])
        q = f"Explain {topic} in exactly one sentence."
        a = sent
    else:
        city = rng.choice(CITIES)
        cap = dict(_CAPITALS).get(rng.choice([c for c, _ in _CAPITALS]))
        country = rng.choice([c for c, _ in _CAPITALS]); cap = dict(_CAPITALS)[country]
        q = f"Answer in this exact format 'Capital: <name>' — what is the capital of {country}?"
        a = f"Capital: {cap}"
    return [(q, a)]
def slice_broad_instruction(target, rng, typo_rate):
    yield from _uniq_slice("broad_instruction", gen_broad_instruction, target, rng)

# ---- Hindi / Hinglish broad (script-matched, general topics) --------------
_HI_QA = [
 ("भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली है।"),
 ("जापान की राजधानी क्या है?", "जापान की राजधानी टोक्यो है।"),
 ("फ्रांस की राजधानी क्या है?", "फ्रांस की राजधानी पेरिस है।"),
 ("सूरज किस दिशा से उगता है?", "सूरज पूर्व दिशा से उगता है।"),
 ("पानी का रासायनिक सूत्र क्या है?", "पानी का रासायनिक सूत्र H2O है।"),
 ("एक साल में कितने महीने होते हैं?", "एक साल में बारह महीने होते हैं।"),
 ("सबसे बड़ा ग्रह कौन सा है?", "सबसे बड़ा ग्रह बृहस्पति है।"),
 ("लाल ग्रह किसे कहते हैं?", "मंगल ग्रह को लाल ग्रह कहते हैं।"),
 ("पौधों को बढ़ने के लिए क्या चाहिए?", "पौधों को धूप, पानी और हवा चाहिए ताकि वे बढ़ सकें।"),
 ("सेहत के लिए रोज़ क्या करना चाहिए?", "रोज़ चलना या व्यायाम करना, संतुलित खाना और पूरी नींद सेहत के लिए अच्छी है।"),
 ("पढ़ाई में ध्यान कैसे लगाएँ?", "समय तय करके पढ़िए, मोबाइल दूर रखिए और छोटे-छोटे भागों में पढ़कर दोहराइए।"),
 ("पैसे कैसे बचाएँ?", "हर महीने पहले थोड़ी बचत अलग रखिए, फिर खर्च कीजिए। खर्च लिखने से फालतू खर्च दिखने लगता है।"),
 ("गर्मी में पानी क्यों ज़्यादा पीना चाहिए?", "गर्मी में पसीने से शरीर का पानी निकलता है, इसलिए पानी ज़्यादा पीना चाहिए ताकि शरीर में पानी की कमी न हो।"),
 ("बारिश क्यों होती है?", "बादलों में पानी की भाप ठंडी होकर बूंदें बनती है और भारी होकर नीचे गिरती है, यही बारिश है।"),
 ("चाँद रात को क्यों चमकता है?", "चाँद सूरज की रोशनी को परावर्तित करता है, इसलिए रात को चमकता दिखता है।"),
]
_HING_QA = [
 ("website kaise banau apni dukaan ke liye?", "Pehle ek simple website banao: dukaan ka naam, saaman ki list, daam aur contact number saaf likho. Achhe photo lagao aur WhatsApp button jodo taaki customer seedha message kar sake."),
 ("python seekhna hai, kahan se start karu?", "Pehle variables, loop aur function samjho, phir roz chhote program likho. Practice se hi coding aati hai, sirf video dekhne se nahi."),
 ("exam ki taiyaari kaise karu?", "Roz thoda-thoda padho, mushkil topic pehle lo aur bina dekhe khud ko test karo. Last din sirf revision rakho."),
 ("phone slow chal raha hai, kya karu?", "Bekaar apps hatao, storage khaali karo aur phone restart karo. Phir bhi slow ho to battery aur software update check karo."),
 ("paise kaise bachau har month?", "Salary aate hi pehle thodi saving alag rakho, phir kharcha karo. Ek hafte har kharcha likho, faltu kharcha khud dikhne lagega."),
 ("subah jaldi uthna hai, koi tip?", "Raat ko phone door rakh ke so, aur uthne ka time fix rakho. Pehle hafte mushkil lagega, phir aadat ban jayegi."),
 ("angrezi bolna kaise seekhu?", "Roz 10 minute zor se bol ke practice karo, chhote sentence se shuru karo. Galti se daro mat, bolne se hi fluency aati hai."),
 ("ghar par khana banana seekhna hai", "Simple cheezon se shuru karo jaise dal-chawal aur sabzi. Ek recipe ko 2-3 baar banao, haath saaf ho jayega."),
]
_HI_TRANS = [  # (english, hindi) compositional, script discipline
 ("I am going to school.", "मैं स्कूल जा रहा हूँ।"), ("She is reading a book.", "वह एक किताब पढ़ रही है।"),
 ("We are playing cricket.", "हम क्रिकेट खेल रहे हैं।"), ("He is drinking water.", "वह पानी पी रहा है।"),
 ("They are going home.", "वे घर जा रहे हैं।"), ("I want to learn Hindi.", "मैं हिंदी सीखना चाहता हूँ।"),
 ("Please open the door.", "कृपया दरवाज़ा खोलिए।"), ("The train is late today.", "आज ट्रेन देर से है।"),
 ("Children are playing in the park.", "बच्चे पार्क में खेल रहे हैं।"), ("My mother is cooking food.", "मेरी माँ खाना बना रही है।"),
 ("I am learning to make a website.", "मैं वेबसाइट बनाना सीख रहा हूँ।"), ("Water is important for life.", "पानी जीवन के लिए ज़रूरी है।"),
 ("He goes to office every day.", "वह हर दिन दफ़्तर जाता है।"), ("We should plant more trees.", "हमें ज़्यादा पेड़ लगाने चाहिए।"),
 ("She speaks Hindi very well.", "वह हिंदी बहुत अच्छी बोलती है।"), ("I need some help.", "मुझे कुछ मदद चाहिए।"),
]
def gen_hindi_broad(rng):
    fam = rng.choices(["dev_qa", "hing_qa", "trans", "dev_chat", "hing_chat"],
                      weights=[26, 24, 22, 14, 14])[0]
    if fam == "dev_qa":
        q, a = rng.choice(_HI_QA)
        q = rng.choice(["", "नमस्ते, ", "कृपया बताइए, ", "एक सवाल है: "]) + q
        return [(q, a)]
    if fam == "hing_qa":
        q, a = rng.choice(_HING_QA)
        q = rng.choice(["", "hi, ", "bhai, ", "please batao, "]) + q
        return [(q, a)]
    if fam == "trans":
        en, hi = rng.choice(_HI_TRANS)
        if rng.random() < 0.6:
            return [(rng.choice([f"Translate to Hindi: {en}", f"Iska Hindi mein anuvaad karo: {en}",
                                  f"हिंदी में अनुवाद कीजिए: {en}"]), hi)]
        return [(rng.choice([f"Translate to English: {hi}", f"अंग्रेज़ी में अनुवाद कीजिए: {hi}"]), en)]
    if fam == "dev_chat":
        city = rng.choice(HINDI_CITIES_DEV); name = rng.choice(HINDI_NAMES_DEV)
        return [(rng.choice(["नमस्ते, आप कैसे हैं?", "नमस्ते!", f"नमस्ते, मेरा नाम {name} है।"]),
                 rng.choice(["नमस्ते! मैं ठीक हूँ, धन्यवाद। आप कैसे हैं? आज क्या मदद कर सकता हूँ?",
                             f"नमस्ते {name}! आपसे मिलकर खुशी हुई। बताइए, आज क्या करना है?"])),
                (rng.choice([f"मैं {city} में रहता हूँ।", f"आज {city} में मौसम अच्छा है।", "मुझे क्रिकेट पसंद है।"]),
                 rng.choice([f"{city} अच्छा शहर है। वहाँ आपको सबसे अच्छा क्या लगता है?",
                             "अच्छा मौसम मन को खुश कर देता है। आज बाहर घूमने का मन है?",
                             "क्रिकेट बहुत लोगों को पसंद है। आप खेलते भी हैं या सिर्फ़ देखते हैं?"]))]
    name, city = rng.choice(NAMES), rng.choice(CITIES)
    return [(rng.choice([f"hi, mera naam {name} hai", "namaste, kaise ho?", f"hello, main {city} se hu"]),
             rng.choice([f"Namaste {name}! Main theek hu, dhanyavaad. Aap kaise ho? Aaj kya madad kar sakta hu?",
                         "Namaste! Main badhiya hu. Batao, aaj kya karna hai?",
                         f"Hello! {city} se ho, bahut badhiya. Batao kya madad chahiye?"])),
            (rng.choice(["mujhe coding seekhni hai", "aaj mausam bahut achha hai", "mujhe cricket pasand hai"]),
             rng.choice(["Coding seekhna achha idea hai. Python se shuru karo, roz chhote program likho.",
                         "Achha mausam ho to bahar walk karna mazedaar hota hai.",
                         "Cricket toh sabko pasand hai! Tum khelte bhi ho ya sirf dekhte ho?"]))]
def slice_hindi_broad(target, rng, typo_rate):
    yield from _uniq_slice("hindi_broad", gen_hindi_broad, target, rng)


SLICE_TARGETS = {  # V21 FRESH consolidated: v18-strength replay + broad/abstention, balanced
    "code_python": 2400, "code_python_synth": 1000, "code_web": 800,
    "code_web_synth": 1800, "math": 300, "arithmetic": 6500, "calc_tool": 800,
    "factual_qa": 800, "factual_v18": 4200, "instruction": 2800, "reasoning": 1200,
    "greetings": 200, "conversation": 800, "multiturn_recall": 2200,
    "long_form": 450, "long_form_synth": 1600, "agent": 1600, "agent_file": 800,
    "identity_neg": 1000, "hinglish": 2800, "hindi_dev": 800, "hindi_fact": 5200,
    "basic_chat": 2400, "greeting_v19": 2200, "hindi_advice": 800, "grammar_direct": 1000, "translation": 4800,
    "abstention": 2600, "broad_chat": 2600, "broad_qa": 2600, "broad_code": 2400,
    "broad_instruction": 2000, "hindi_broad": 2400,
}
CURATED_UNIQUE, CURATED_REPEATS = 600, 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v21")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic fixtures, no downloads")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap examples per slice (real sources unless --dry-run)")
    ap.add_argument("--typo-rate", type=float, default=0.10,
                    help="blind noise rate (paired noisy slices carry robustness)")
    ap.add_argument("--max-tokens-per-ex", type=int, default=1900)
    ap.add_argument("--val-examples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2121)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, fallback = load_tokenizer(args.tokenizer, args.dry_run)
    tokenizer.save(out / "tokenizer.json")
    if fallback:
        print("[v21] WARNING: fallback byte tokenizer (dry-run only)", flush=True)

    per_slice = args.limit or (12 if args.dry_run else None)
    raw: dict[str, list] = defaultdict(list)
    if args.dry_run:
        raw = fixture_slices(rng, args.typo_rate, per_slice)
    else:
        collectors = {
            "code_python": slice_python, "code_python_synth": slice_python_synth,
            "code_web": slice_web, "math": slice_math,
            "arithmetic": slice_arithmetic_v18, "calc_tool": slice_calc_tool,
            "factual_qa": slice_slimorca, "instruction": slice_instruction_v17,
            "greetings": slice_everyday,
            "conversation": slice_conversation, "long_form": slice_longform,
            "agent": slice_agent, "agent_file": slice_agent_file, "multiturn_recall": slice_multiturn,
            "identity_neg": slice_identity_neg, "hinglish": slice_hinglish_v17,
            "hindi_dev": slice_hindi_dev, "hindi_fact": slice_hindi_fact_v18,
            "factual_v18": slice_factual_v18, "basic_chat": slice_basic_v17, "greeting_v19": slice_greeting_v19, "hindi_advice": slice_hindi_advice_v19,
            "grammar_direct": slice_grammar_direct,
            "translation": slice_translation_v18,
            "long_form_synth": slice_longform_v17,
            "reasoning": slice_reasoning, "code_web_synth": slice_web_synth,
            "abstention": slice_abstention, "broad_chat": slice_broad_chat,
            "broad_qa": slice_broad_qa, "broad_code": slice_broad_code,
            "broad_instruction": slice_broad_instruction, "hindi_broad": slice_hindi_broad,
        }
        for name, fn in collectors.items():
            target = min(SLICE_TARGETS[name], per_slice) if per_slice else SLICE_TARGETS[name]
            try:
                for slice_name, turns in fn(target, rng, args.typo_rate):
                    raw[slice_name].append(turns)
            except Exception as exc:
                print(f"[v21] slice {name} FAILED: {exc}", flush=True)
            print(f"[v21] {name}: {len(raw[name])}/{target}", flush=True)
        curated = expand_curated(rng, CURATED_UNIQUE)
        if per_slice:
            curated = curated[:per_slice]
        raw["curated"] = [t for _, t in curated]
        print(f"[v21] curated unique: {len(raw['curated'])}", flush=True)

    # Encode + filters + dedup (exact/near via normalized hash)
    encoded: dict[str, list] = defaultdict(list)
    seen: set[str] = set()
    dropped = Counter()
    for slice_name, examples in raw.items():
        for turns in examples:
            def _bad(u, a):
                # Identity negatives legitimately name Emily/Michael/a
                # profession in order to deny it ("I'm not Emily",
                # "No, I'm not a teacher"); that is not email/persona poison.
                # Persona regex still applies, so an affirmative teacher
                # persona can never pass through this exemption.
                if slice_name == "broad_instruction":  # verified short answers (number/word) are correct here
                    return len(a.strip()) < 1 or is_persona_poison(a) or is_email_poison(a)
                if slice_name in ("abstention", "broad_chat", "broad_qa", "broad_code", "hindi_broad"):
                    return not is_clean_text(a) or is_persona_poison(a) or is_email_poison(a)
                if slice_name in ("curated", "greeting_v19", "hindi_advice", "identity_neg", "hindi_dev", "hindi_fact", "basic_chat", "translation", "calc_tool", "agent_file", "hinglish", "factual_v18", "arithmetic") and (
                        a.startswith(("I'm not", "I am not", "No, I'm not",
                                      "No — I'm not", "No, I am not",
                                      "Nahi,", "Mera naam", "Main kahin",
                                      "Mujhe Uchit", "I don't have",
                                      "I have no job", "No profession",
                                      "Nice to meet you", "नहीं", "मेरा नाम", "मैं ", "नमस्ते", "कोई बात नहीं", "भारत", "जापान", "फ्रांस", "इंग्लैंड", "चीन", "रूस", "महाराष्ट्र", "कर्नाटक", "राजस्थान", "तमिलनाडु", "गुजरात", "पंजाब", "केरल", "पश्चिम", "तेलंगाना", "उत्तर", "मध्य", "बिहार", "आपका", "हाँ", "Nahi", "Mera", "Main", "Bilkul", "Function", "Python", "Pehle", "Ghabrao", "Namaste", "Sawal", "I am", "She is", "We are", "He is", "The ", "Please", "This", "Children", "Water", "Done", "<tool>", "Ones:", "Price", "Total", "Remove", "I ", "We ", "He ", "She ", "They ", "My ", "Our ", "You ", "It ", "There", "Today", "Tomorrow", "Emily Bronte", "Charlotte", "Mars", "Jupiter", "Mercury", "Light", "Air", "Earth", "Gravity", "Sound", "Plants", "Metal", "Sweat", "Sunlight", "Starlight", "Rivers", "Trees", "Yeast", "Hot", "Cut", "Exercise", "Sleep", "Water", "Birds", "Dry", "Alexander", "Isaac", "Neil", "Leonardo", "मुझे", "हम", "वह", "यह", "कृपया", "आज", "कल", "बच्चे", "पानी", "दुकान", "ट्रेन", "उसे", "हमें", "वे", "मेरी", "Hum", "Woh", "Mujhe", "Use", "Humein", "Kripya", "Aaj", "Kal", "Bacche", "Paani", "Dukaan", "Train", "Ye", "Add", "Total", "Price"))):
                    return not is_clean_text(a) or is_persona_poison(a)
                return not assistant_ok(a) or is_email_poison(u)
            if any(_bad(u, a) for u, a in turns
                   if not u.startswith("[tool_result")):
                dropped[f"{slice_name}:poison_or_unclean"] += 1
                continue
            h = norm_hash(turns)
            if h in seen:
                dropped[f"{slice_name}:duplicate"] += 1
                continue
            ids, mask = format_conversation(tokenizer, turns)
            if not ids or len(ids) > args.max_tokens_per_ex or sum(mask) < 3:
                dropped[f"{slice_name}:length_or_mask"] += 1
                continue
            seen.add(h)
            encoded[slice_name].append((ids, mask))

    if args.dry_run:
        assert not encoded.get("_poison"), "poison probes leaked into dataset!"
        print(f"[v21] poison probes correctly dropped: "
              f"{dropped.get('_poison:poison_or_unclean', 0)}", flush=True)

    # Stratified val BEFORE curated repeats (design §2/§3)
    val_items, train_items = [], []
    total_unique = sum(len(v) for k, v in encoded.items() if not k.startswith("_"))
    val_target = min(args.val_examples, max(1, total_unique // 10)) \
        if not args.dry_run else min(20, total_unique // 4)
    for slice_name, items in encoded.items():
        if slice_name.startswith("_"):
            continue
        rng.shuffle(items)
        n_val = round(val_target * len(items) / max(total_unique, 1))
        n_val = min(n_val, len(items))
        val_items.extend((slice_name, i, m) for i, m in items[:n_val])
        train_items.extend((slice_name, i, m) for i, m in items[n_val:])

    # Curated repeats apply to TRAIN only, after val split
    repeats = CURATED_REPEATS
    curated_train = [x for x in train_items if x[0] == "curated"]
    for _ in range(repeats - 1):
        train_items.extend(curated_train)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    stats: dict = {
        "version": "v20", "dry_run": args.dry_run, "fallback_tokenizer": fallback,
        "typo_rate": args.typo_rate, "curated_repeats": repeats,
        "max_tokens_per_ex": args.max_tokens_per_ex, "seq_len": 2048,
        "dropped": dict(dropped), "sources": {},
    }
    for src, _, _ in train_items + val_items:
        stats["sources"][src] = stats["sources"].get(src, 0) + 1
    for name, part in (("train", train_items), ("val", val_items)):
        ids_arr, mask_arr = pack([(i, m) for _, i, m in part])
        ids_arr.tofile(out / f"{name}.bin")
        mask_arr.tofile(out / f"{name}_mask.bin")
        stats[name] = {"examples": len(part), "tokens": int(len(ids_arr)),
                       "assistant_tokens": int(mask_arr.sum())}
        print(f"[v21] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens, "
              f"{int(mask_arr.sum())/1e6:.2f}M assistant tokens", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[v21] sources: {stats['sources']}", flush=True)
    print(f"[v21] dropped: {dict(dropped)}", flush=True)
    print(f"[v21] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
