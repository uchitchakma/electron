"""Create a small shared DiLoCo round for multi-device tests.

Packages a tiny Electron checkpoint, a token shard and a validation slice so
workers on different accounts/devices can train from exactly the same state.

  .venv/bin/python scripts/make_round.py --out kaggle_round0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from electron.diloco import init_round
from electron.model import Electron, ModelConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kaggle_output/data/train.bin")
    ap.add_argument("--val", default="kaggle_output/data/val.bin")
    ap.add_argument("--out", default="kaggle_round0")
    ap.add_argument("--train-tokens", type=int, default=2_000_000)
    ap.add_argument("--val-tokens", type=int, default=100_000)
    ap.add_argument("--dataset-id", default="uchitchakma/electron-round0")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = np.memmap(args.data, dtype=np.uint16, mode="r")[: args.train_tokens]
    train.astype(np.uint16).tofile(out / "train.bin")
    val = np.memmap(args.val, dtype=np.uint16, mode="r")[: args.val_tokens]
    val.astype(np.uint16).tofile(out / "val.bin")

    cfg = {"vocab_size": 4096, "d_model": 128, "n_layers": 4, "n_heads": 4,
           "n_kv_heads": 2, "d_ff": 384, "max_seq_len": 256,
           "rope_theta": 10000.0, "tie_embeddings": True}
    torch.manual_seed(0)
    model = Electron(ModelConfig.from_dict(cfg))
    torch.save({"model": model.state_dict(),
                "config": {"model": cfg, "train": {"seq_len": 128}},
                "step": 0, "tokens_seen": 0, "best_val": float("nan")}, out / "init.pt")
    init_round(out / "init.pt", out / "round_000")

    owner, slug = args.dataset_id.split("/", 1)
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": slug.replace("-", " ").title(), "id": args.dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[round] {out}: {n_params/1e6:.2f}M params, "
          f"{args.train_tokens/1e6:.1f}M train / {args.val_tokens/1e3:.0f}k val tokens")


if __name__ == "__main__":
    main()
