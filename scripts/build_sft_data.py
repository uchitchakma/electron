"""Build Electron-Coder's SFT dataset from open datasets, into one chat schema.

Sources (all openly licensed on Hugging Face):
  1. thoughtworks/agentic-coding-trajectories   -> SWE-agent coding trajectories (tool use in a repo)
  2. NousResearch/hermes-function-calling-v1    -> tool/function calling + JSON-mode agentic turns
  3. nvidia/OpenCodeReasoning-2 (python shard)  -> competitive-programming reasoning + solution
  4. open-thoughts/OpenThoughts-114k            -> general reasoning traces

Everything is normalized to ``{"messages": [{"role": ..., "content": ...}], "source": ...}``
and written as JSONL (train/val). Chat rendering happens in ``electron/sft.py``.

Run on Kaggle (needs internet):  python scripts/build_sft_data.py --out sft
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path


def _clean_content(x) -> str:
    if x is None:
        return ""
    if not isinstance(x, str):
        x = json.dumps(x) if isinstance(x, (dict, list)) else str(x)
    return x.strip()


def _norm_role(r) -> str:
    r = (r or "").strip().lower()
    if r in ("system",):
        return "system"
    if r in ("assistant", "gpt", "model"):
        return "assistant"
    return "user"  # human, user, tool, observation, ...


def _normalize(msgs: list[dict], max_chars: int) -> list[dict] | None:
    """Keep well-formed role/content messages, fit within max_chars, end on assistant."""
    out: list[dict] = []
    total = 0
    for m in msgs:
        role = _norm_role(m.get("role") or m.get("from"))
        content = _clean_content(m.get("content") if "content" in m else m.get("value"))
        if not content:
            continue
        if len(content) > max_chars:
            # Keep both ends: the beginning sets up the task, the end holds the final
            # answer/solution. Dropping only the end would teach the model to trail off.
            head = int(max_chars * 0.6)
            tail = max_chars - head - 30
            content = content[:head].rstrip() + "\n...[truncated]...\n" + content[-tail:].lstrip()
        if total + len(content) > max_chars and out:
            break
        out.append({"role": role, "content": content})
        total += len(content)
    # Drop dangling trailing non-assistant turns: we only train on assistant text,
    # and a conversation ending in a prompt (observation/user) teaches nothing.
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if not out or not any(m["role"] == "assistant" and len(m["content"]) >= 20 for m in out):
        return None
    return out


def build_agentic(max_rows: int = 3000, max_tokens: int = 2200) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("thoughtworks/agentic-coding-trajectories", split="train")
    rng = random.Random(7)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    items: list[dict] = []
    for i in idx:
        row = ds[i]
        if row.get("total_tokens") and row["total_tokens"] > max_tokens:
            continue
        try:
            raw = json.loads(row["messages_json"])
        except Exception:
            continue
        msgs = _normalize(raw, max_chars=9000)
        if msgs is not None and any(m["role"] == "assistant" for m in msgs):
            items.append({"messages": msgs, "source": "agentic-trajectories"})
            if len(items) >= max_rows:
                break
    print(f"[sft-data] agentic trajectories: {len(items)}")
    return items


def build_hermes(max_rows: int = 9000) -> list[dict]:
    from datasets import load_dataset

    items: list[dict] = []
    for cfg in ("func_calling", "glaive_func_calling", "json_mode_agentic"):
        try:
            ds = load_dataset("NousResearch/hermes-function-calling-v1", cfg, split="train")
        except Exception as e:  # configs change between dataset versions
            print(f"[sft-data] hermes {cfg} unavailable: {e}")
            continue
        for row in ds:
            conv = row.get("conversations")
            if not conv:
                continue
            msgs = _normalize(conv, max_chars=6000)
            if msgs is not None:
                items.append({"messages": msgs, "source": f"hermes-{cfg}"})
            if len(items) >= max_rows:
                break
        print(f"[sft-data] hermes after {cfg}: {len(items)}")
        if len(items) >= max_rows:
            break
    return items


def build_code_reasoning(max_rows: int = 4500) -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(
        "nvidia/OpenCodeReasoning-2",
        "train/python/train-00000-of-00070.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(path)
    cols = set(table.column_names)
    print(f"[sft-data] OpenCodeReasoning-2 columns: {sorted(cols)}")
    rows = table.to_pylist()
    random.Random(11).shuffle(rows)

    items: list[dict] = []
    for r in rows:
        question = _clean_content(r.get("question") or r.get("input") or r.get("prompt"))
        sol = _clean_content(r.get("solution") or r.get("output"))
        reason = _clean_content(r.get("r1_generation") or r.get("reasoning") or r.get("reasoning_content"))
        if not question or not (sol or reason):
            continue
        # Prefer the model's reasoning trace, then the solution if not already inside it.
        if reason and sol and sol not in reason:
            answer = reason + "\n\n### Final solution\n```python\n" + sol + "\n```"
        else:
            answer = reason or sol
        if not (60 <= len(answer) <= 6000) or len(question) > 4000:
            continue
        msgs = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        items.append({"messages": msgs, "source": "opencode-reasoning"})
        if len(items) >= max_rows:
            break
    print(f"[sft-data] code reasoning: {len(items)}")
    return items


def build_reasoning(max_rows: int = 4500) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
    ds = ds.shuffle(seed=3, buffer_size=500)
    items: list[dict] = []
    n_seen = 0
    for row in ds:
        n_seen += 1
        msgs = _normalize(row.get("conversations") or [], max_chars=7000)
        if msgs is None:
            continue
        sysmsg = _clean_content(row.get("system"))
        if sysmsg and (not msgs or msgs[0]["role"] != "system"):
            msgs = [{"role": "system", "content": sysmsg[:2000]}] + msgs
        items.append({"messages": msgs, "source": "openthoughts"})
        if len(items) >= max_rows or n_seen > 20000:
            break
    print(f"[sft-data] general reasoning: {len(items)} (seen {n_seen})")
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sft")
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--agentic", type=int, default=3000)
    ap.add_argument("--hermes", type=int, default=9000)
    ap.add_argument("--code", type=int, default=4500)
    ap.add_argument("--reasoning", type=int, default=4500)
    ap.add_argument("--skip-reasoning", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data: list[dict] = []
    for fn, kw in (
        (build_agentic, {"max_rows": args.agentic}),
        (build_hermes, {"max_rows": args.hermes}),
        (build_code_reasoning, {"max_rows": args.code}),
    ):
        try:
            data.extend(fn(**kw))
        except Exception as e:
            print(f"[sft-data] {fn.__name__} FAILED: {type(e).__name__}: {e}")
    if not args.skip_reasoning:
        try:
            data.extend(build_reasoning(max_rows=args.reasoning))
        except Exception as e:
            print(f"[sft-data] build_reasoning FAILED: {type(e).__name__}: {e}")

    random.Random(42).shuffle(data)
    n_val = max(50, int(len(data) * args.val_frac))
    val, train = data[:n_val], data[n_val:]
    for name, rows in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for r in data:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    avg_chars = sum(sum(len(m["content"]) for m in r["messages"]) for r in data) / max(len(data), 1)
    stats = {
        "total": len(data), "train": len(train), "val": len(val),
        "sources": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "avg_chars_per_conversation": round(avg_chars),
        "files": {"train": str(out / "train.jsonl"), "val": str(out / "val.jsonl")},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
