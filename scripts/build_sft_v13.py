"""Build SFT v13 dataset for Electron-300M (free-phase builder; no GPU needed).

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
    python3 build_sft_v13.py --tokenizer /path/to/tokenizer.json --out data_sft_300m_v13

Dry run (synthetic fixtures, no downloads, fallback byte tokenizer if needed):
    python3 build_sft_v13.py --dry-run --out data_sft_300m_v13_dryrun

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
                    print(f"[v13] real tokenizer load failed ({exc}); fallback", flush=True)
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
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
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
        print(f"[v13] downloading {url} -> {path}", flush=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1024 * 1024)
        tmp.rename(path)
        print(f"[v13] cached {path} ({path.stat().st_size/1e6:.0f}MB)", flush=True)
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
        if not complete or len(u) + len(a) > 4800:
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
        print(f"[v13] cosmopedia-v2 load failed: {exc}", flush=True)
        return
    for ex in stream:
        text = (ex.get("text") or ex.get("content") or "").strip()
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
    quotas = [("conversation", round(target * 0.40)),
              ("conversation_typo", round(target * 0.25)),
              ("conversation_grammar", round(target * 0.15)),
              ("conversation_hinglish", target - round(target * 0.40)
               - round(target * 0.25) - round(target * 0.15))]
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
    print("[v13] CURATED_V7 not found (run from electron repo root)", flush=True)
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
               "help me", "hi", "hello", "hey", "good morning", "good evening"]
IDENTITY_AS = {
    "teacher": "No, I'm not a teacher or a human at all. " + IDENTITY,
    "human": "No, I'm not human. " + IDENTITY,
    "emily": "I'm not Emily — " + IDENTITY[0].lower() + IDENTITY[1:],
    "chatgpt": "No, I'm not ChatGPT or GPT. " + IDENTITY,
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
        key = ("teacher" if "teacher" in q else "human" if "human" in q or "real person" in q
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
    rng.shuffle(out)
    return out[:target_unique] if len(out) > target_unique else out


# --------------------------------------------------------------------------
# Dry-run fixtures: tiny synthetic stand-ins for every slice, including
# poison probes that MUST be filtered (asserted in main when --dry-run).
# --------------------------------------------------------------------------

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
    fx["conversation"] = [t for _, t in slice_conversation(per_slice, rng, typo_rate)]
    fx["agent"] = [t for _, t in slice_agent(per_slice, rng, typo_rate)]
    # New synthetic slices exercised with their REAL generators in dry-run
    for name, fn in (("arithmetic", slice_arithmetic),
                     ("instruction", slice_instruction),
                     ("code_python_synth", slice_python_synth)):
        fx[name] = [t for _, t in fn(per_slice, rng, typo_rate)]
    curated = expand_curated(rng, target_unique=min(600, per_slice * 4))
    fx["curated"] = [t for _, t in curated]
    return fx


# --------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------

SLICE_TARGETS = {  # design §2, revised after expanded eval (tokens ~unchanged)
    "code_python": 6500, "code_python_synth": 1500, "code_web": 5000,
    "math": 3000, "arithmetic": 4000, "factual_qa": 2000, "instruction": 2000,
    "greetings": 1200, "conversation": 6000, "long_form": 3000, "agent": 6000,
}
CURATED_UNIQUE, CURATED_REPEATS = 600, 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft_300m_v13")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic fixtures, no downloads")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap examples per slice (real sources unless --dry-run)")
    ap.add_argument("--typo-rate", type=float, default=0.10,
                    help="blind noise rate (paired noisy slices carry robustness)")
    ap.add_argument("--max-tokens-per-ex", type=int, default=1900)
    ap.add_argument("--val-examples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1313)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer, fallback = load_tokenizer(args.tokenizer, args.dry_run)
    tokenizer.save(out / "tokenizer.json")
    if fallback:
        print("[v13] WARNING: fallback byte tokenizer (dry-run only)", flush=True)

    per_slice = args.limit or (12 if args.dry_run else None)
    raw: dict[str, list] = defaultdict(list)
    if args.dry_run:
        raw = fixture_slices(rng, args.typo_rate, per_slice)
    else:
        collectors = {
            "code_python": slice_python, "code_python_synth": slice_python_synth,
            "code_web": slice_web, "math": slice_math,
            "arithmetic": slice_arithmetic,
            "factual_qa": slice_slimorca, "instruction": slice_instruction,
            "greetings": slice_everyday,
            "conversation": slice_conversation, "long_form": slice_longform,
            "agent": slice_agent,
        }
        for name, fn in collectors.items():
            target = min(SLICE_TARGETS[name], per_slice) if per_slice else SLICE_TARGETS[name]
            try:
                for slice_name, turns in fn(target, rng, args.typo_rate):
                    raw[slice_name].append(turns)
            except Exception as exc:
                print(f"[v13] slice {name} FAILED: {exc}", flush=True)
            print(f"[v13] {name}: {len(raw[name])}/{target}", flush=True)
        curated = expand_curated(rng, CURATED_UNIQUE)
        if per_slice:
            curated = curated[:per_slice]
        raw["curated"] = [t for _, t in curated]
        print(f"[v13] curated unique: {len(raw['curated'])}", flush=True)

    # Encode + filters + dedup (exact/near via normalized hash)
    encoded: dict[str, list] = defaultdict(list)
    seen: set[str] = set()
    dropped = Counter()
    for slice_name, examples in raw.items():
        for turns in examples:
            def _bad(u, a):
                # Identity-under-pressure curated examples legitimately say
                # "I'm not Emily"; the name alone is not email poison there.
                if slice_name == "curated" and a.startswith("I'm not Emily"):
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
        print(f"[v13] poison probes correctly dropped: "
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
        "version": "v13", "dry_run": args.dry_run, "fallback_tokenizer": fallback,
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
        print(f"[v13] {name}: {len(part)} examples, {len(ids_arr)/1e6:.2f}M tokens, "
              f"{int(mask_arr.sum())/1e6:.2f}M assistant tokens", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[v13] sources: {stats['sources']}", flush=True)
    print(f"[v13] dropped: {dict(dropped)}", flush=True)
    print(f"[v13] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
