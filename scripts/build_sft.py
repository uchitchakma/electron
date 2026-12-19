"""Build a packed SFT dataset from a public instruction set.

Writes flat uint16 token ids plus a uint8 mask (1 = assistant token the loss
should learn from). `electron.train` cuts them into seq_len windows, so ids and
mask stay aligned.

Template (the special tokens already exist in the 32k vocab):

    <|user|> instruction [context] <|end|><|assistant|> response <|end|>

Loss is masked to the response and its closing <|end|> so the model learns when
to stop, and never learns to imitate the user's text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from electron.tokenizer import BPETokenizer


def format_example(tokenizer: BPETokenizer, instruction: str, context: str,
                   response: str) -> tuple[list[int], list[int]]:
    """Token ids for one turn plus a per-token loss mask (1 = assistant)."""
    sp = tokenizer.special_ids
    user_text = instruction.strip()
    if context and context.strip():
        user_text += "\n\n" + context.strip()
    prompt_ids = [sp["<|user|>"]] + tokenizer.encode(user_text) + [sp["<|end|>"], sp["<|assistant|>"]]
    resp_ids = tokenizer.encode(response.strip()) + [sp["<|end|>"]]
    return prompt_ids + resp_ids, [0] * len(prompt_ids) + [1] * len(resp_ids)


def pack(examples: list[tuple[list[int], list[int]]]) -> tuple[np.ndarray, np.ndarray]:
    ids: list[int] = []
    mask: list[int] = []
    for ex_ids, ex_mask in examples:
        ids.extend(ex_ids)
        mask.extend(ex_mask)
    return np.asarray(ids, dtype=np.uint16), np.asarray(mask, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_sft")
    ap.add_argument("--dataset", default="databricks/databricks-dolly-15k")
    ap.add_argument("--split", default="train")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--val-examples", type=int, default=300)
    ap.add_argument("--min-response-tokens", type=int, default=4)
    args = ap.parse_args()

    from datasets import load_dataset

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer.load(args.tokenizer)
    tokenizer.save(out / "tokenizer.json")

    rows = []
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    for i, ex in enumerate(ds):
        if args.max_examples is not None and i >= args.max_examples:
            break
        instruction = ex.get("instruction") or ""
        response = ex.get("response") or ""
        context = ex.get("context") or ""
        if not instruction.strip() or not response.strip():
            continue
        ids, mask = format_example(tokenizer, instruction, context, response)
        if sum(mask) < args.min_response_tokens:
            continue
        rows.append((ids, mask))
        if (i + 1) % 2000 == 0:
            print(f"[sft] read {i + 1} examples, kept {len(rows)}", flush=True)

    assert len(rows) > args.val_examples + 10, f"only {len(rows)} usable examples"
    val_rows, train_rows = rows[-args.val_examples:], rows[:-args.val_examples]

    stats = {"dataset": args.dataset, "template": "<|user|>...<|end|><|assistant|>...<|end|>"}
    for name, part in (("train", train_rows), ("val", val_rows)):
        ids, mask = pack(part)
        ids.tofile(out / f"{name}.bin")
        mask.tofile(out / f"{name}_mask.bin")
        stats[name] = {"examples": len(part), "tokens": int(len(ids)),
                       "assistant_tokens": int(mask.sum())}
        print(f"[sft] {name}: {len(part)} examples, {len(ids)/1e6:.2f}M tokens, "
              f"{mask.sum()/1e6:.2f}M assistant tokens", flush=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
