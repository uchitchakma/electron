"""Local proof that DiLoCo-style round-based training converges.

Simulates several workers on one machine (CPU) over the TinyStories token file
from the 25M run: each round every worker trains H steps from the same global
checkpoint, the coordinator aggregates their deltas, and held-out loss is
measured before/after.

  .venv/bin/python scripts/diloco_experiment.py \
      --data kaggle_output/data/train.bin --val kaggle_output/data/val.bin \
      --rounds 3 --workers 2 --steps 100
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from electron.diloco import _eval_state, coord, init_round, worker_train
from electron.model import Electron, ModelConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="kaggle_output/data/train.bin")
    ap.add_argument("--val", default="kaggle_output/data/val.bin")
    ap.add_argument("--out", default="runs/diloco-experiment")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--inner-lr", type=float, default=3e-4)
    ap.add_argument("--mode", choices=["distributed", "single"], default="distributed")
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--val-batches", type=int, default=10)
    ap.add_argument("--ema-decay", type=float, default=0.0)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # Same 4k tokenizer as the 25M corpus; a small Electron keeps CPU runtime low.
    cfg = {"vocab_size": 4096, "d_model": 128, "n_layers": 4, "n_heads": 4,
           "n_kv_heads": 2, "d_ff": 384, "max_seq_len": 256,
           "rope_theta": 10000.0, "tie_embeddings": True}
    torch.manual_seed(0)
    model = Electron(ModelConfig.from_dict(cfg))
    n_params = sum(p.numel() for p in model.parameters())
    ckpt = {"model": model.state_dict(),
            "config": {"model": cfg, "train": {"seq_len": args.seq_len}},
            "step": 0, "tokens_seen": 0, "best_val": float("nan")}
    torch.save(ckpt, out / "init.pt")

    round_dir = out / "round_000"
    init_round(out / "init.pt", round_dir)

    if args.mode == "single":
        # Same total tokens as `rounds x workers x steps`, but one continuous worker.
        total_steps = args.rounds * args.workers * args.steps
        info = worker_train(round_dir, args.data, round_dir, worker_id="single",
                            steps=total_steps, batch_size=args.batch_size,
                            seq_len=args.seq_len, lr=args.inner_lr, device="cpu", seed=7)
        delta = torch.load(round_dir / "delta_single.pt", map_location="cpu", weights_only=False)
        global_state = torch.load(round_dir / "global.pt", map_location="cpu", weights_only=False)["model"]
        merged = {k: global_state[k] + delta[k] for k in global_state}
        val = _eval_state(merged, {"model": cfg}, args.val, args.seq_len, batches=args.val_batches)
        print(f"[exp] single worker: {total_steps} steps, {info['tokens']:,} tokens -> val {val:.4f}")
        return
    val0 = _eval_state(torch.load(round_dir / "global.pt", map_location="cpu",
                                  weights_only=False)["model"],
                       {"model": cfg}, args.val, args.seq_len, batches=5)
    print(f"[exp] {n_params/1e6:.2f}M params | initial val {val0:.4f}")
    print(f"{'round':>5} {'val_before':>10} {'val_after':>10} {'accepted':>9} {'tokens':>12}")

    for r in range(args.rounds):
        for w in range(args.workers):
            worker_train(round_dir, args.data, round_dir, worker_id=f"w{w}",
                         steps=args.steps, batch_size=args.batch_size,
                         seq_len=args.seq_len, lr=args.inner_lr, device="cpu",
                         seed=1000 * r + w)
        next_dir = out / f"round_{r + 1:03d}"
        meta = coord(round_dir, next_dir, outer_lr=args.outer_lr, beta=args.beta,
                     stale_decay=0.8, val_data=args.val, val_batches=args.val_batches,
                     seq_len=args.seq_len, ema_decay=args.ema_decay)
        ema = f" {meta['ema_val']:>10.4f}" if meta.get('ema_val') is not None else ""
        print(f"{meta['round']:>5} {meta['val_before']:>10.4f} {meta['val_after']:>10.4f} "
              f"{str(meta['accepted']):>9} {meta['tokens_seen']:>12,}{ema}")
        round_dir = next_dir


if __name__ == "__main__":
    main()
