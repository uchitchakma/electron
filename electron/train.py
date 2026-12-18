"""Resumable pretraining loop.

Designed for interruptible free compute (Kaggle sessions die, quotas run out):
every checkpoint contains the model, optimizer state, step count and tokens
seen, so training resumes exactly where it stopped.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch

from .backends import autocast as backend_autocast
from .backends import mark_step, optimizer_step, pick_device as backend_pick_device, verify_tpu_device
from .data import TokenDataset
from .model import ModelConfig, Electron

PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "One day, a small dog named Max found a big red ball.",
    "The sun was shining and the birds were singing.",
]


def get_lr(step: int, warmup: int, max_steps: int, base_lr: float, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    if step >= max_steps:
        return base_lr * min_ratio
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def pick_device(requested: str = "auto") -> torch.device:
    return backend_pick_device(requested)


def make_autocast(device: torch.device, dtype: str):
    """Return (autocast_ctx_factory, scaler). T4 has no bf16, so fall back to fp16."""
    if device.type == "xla":
        return (lambda: backend_autocast(device, dtype)), None
    if device.type != "cuda":
        return None, None
    if dtype == "auto":
        # Native bf16 needs Ampere+ (compute capability >= 8.0). T4 is 7.5, and
        # torch.cuda.is_bf16_supported() may still say True via emulation, which is slow.
        native_bf16 = (
            torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        dtype = "bf16" if native_bf16 else "fp16"
    if dtype == "bf16":
        return (lambda: torch.autocast("cuda", dtype=torch.bfloat16)), None
    if dtype == "fp16":
        return (lambda: torch.autocast("cuda", dtype=torch.float16)), torch.amp.GradScaler("cuda")
    return None, None


def bits_per_byte(loss: float, n_tokens: int, n_bytes: int) -> float:
    """Tokenizer-independent quality: cross-entropy bits spread over UTF-8 bytes."""
    if n_tokens <= 0 or n_bytes <= 0:
        return float("nan")
    return (loss / math.log(2)) * (n_tokens / n_bytes)


@torch.no_grad()
def evaluate(model: Electron, val_ds: TokenDataset, batch_size: int, device,
             batches: int = 20, seq_len: int = 512) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    losses = []
    for _ in range(batches):
        x, y = val_ds.get_batch(batch_size, device, generator=gen)
        _, loss, _ = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def sample(model: Electron, tokenizer, prompts: list[str], device, max_new_tokens: int = 100) -> list[str]:
    model.eval()
    out_texts = []
    for prompt in prompts:
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        ids = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.8,
                             top_k=50, top_p=0.95, use_cache=True)
        out_texts.append(tokenizer.decode(ids[0].tolist()))
    model.train()
    return out_texts


def load_checkpoint(path: Path, model: Electron, optimizer, device) -> dict:
    """Restore a checkpoint device-independently.

    map_location must be CPU: torch cannot restore storages tagged with an XLA
    (or other non-CPU) device. Optimizer state is moved to `device` afterwards.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    saved_groups = [len(g["params"]) for g in ckpt["optimizer"]["param_groups"]]
    live_groups = [len(g["params"]) for g in optimizer.param_groups]
    print(f"[train] ckpt step {ckpt.get('step')} optimizer groups saved={saved_groups} "
          f"live={live_groups}")
    try:
        optimizer.load_state_dict(ckpt["optimizer"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
    except Exception as e:
        # Losing AdamW moments is far cheaper than losing the whole session.
        print(f"[train] WARNING: optimizer restore failed ({type(e).__name__}: {e}); "
              f"continuing with a fresh optimizer")
    return ckpt


def save_checkpoint(path: Path, model: Electron, optimizer, step: int, tokens_seen: int,
                    best_val: float, cfg: dict) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val": best_val,
        "config": cfg,
    }, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-batches", type=int, default=20)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    mcfg = ModelConfig.from_dict(cfg["model"])
    tcfg = dict(cfg["train"])
    for key, val in (("batch_size", args.batch_size), ("grad_accum", args.grad_accum), ("lr", args.lr)):
        if val is not None:
            tcfg[key] = val
    max_steps = args.max_steps or tcfg["max_steps"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    device = verify_tpu_device(pick_device(args.device))
    autocast_factory, scaler = make_autocast(device, args.dtype)
    print(f"[train] device={device} dtype={args.dtype} "
          f"gpu_capability={torch.cuda.get_device_capability(device) if device.type == 'cuda' else 'n/a'} "
          f"cuda_bf16={torch.cuda.is_bf16_supported() if device.type == 'cuda' else 'n/a'}")

    tokenizer = None
    from .tokenizer import BPETokenizer
    tok_path = tcfg.get("tokenizer", "data/tokenizer.json")
    if Path(tok_path).exists():
        tokenizer = BPETokenizer.load(tok_path)
        print(f"[train] tokenizer {tokenizer}")

    train_ds = TokenDataset(tcfg["data"], tcfg["seq_len"])
    val_ds = TokenDataset(tcfg["val_data"], tcfg["seq_len"])
    print(f"[train] train tokens={train_ds.n_tokens/1e6:.1f}M val tokens={val_ds.n_tokens/1e6:.2f}M")

    model = Electron(mcfg).to(device)
    print(f"[train] parameters: {model.num_parameters()/1e6:.2f}M "
          f"(non-embedding {model.num_parameters(non_embedding=True)/1e6:.2f}M)")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() < 2 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.get("weight_decay", 0.1)},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=tcfg["lr"], betas=(0.9, 0.95), eps=1e-8,
    )

    step = 0
    tokens_seen = 0
    best_val = float("inf")
    if args.resume and (out_dir / "latest.pt").exists():
        ckpt = load_checkpoint(out_dir / "latest.pt", model, optimizer, device)
        step = ckpt["step"]
        tokens_seen = ckpt["tokens_seen"]
        best_val = ckpt.get("best_val", float("inf"))
        print(f"[train] resumed at step {step:,} ({tokens_seen/1e6:.1f}M tokens)")

    seq_len = tcfg["seq_len"]
    batch_size = tcfg["batch_size"]
    grad_accum = tcfg.get("grad_accum", 1)
    tokens_per_step = batch_size * grad_accum * seq_len
    warmup = tcfg.get("warmup_steps", 200)
    min_ratio = tcfg.get("min_lr_ratio", 0.1)
    eval_interval = tcfg.get("eval_interval", 500)
    ckpt_interval = tcfg.get("ckpt_interval", 500)
    log_interval = tcfg.get("log_interval", 20)
    sample_interval = tcfg.get("sample_interval", 1000)

    metrics_path = out_dir / "metrics.csv"
    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "tokens", "loss", "val_loss", "bpb", "lr", "tok_per_s"])

    val_bytes = int(tcfg.get("val_bytes") or 0)

    samples_path = out_dir / "samples.txt"
    t_start = time.time()
    start_step = step
    tokens_since_log = 0
    t_log = time.time()
    model.train()

    print(f"[train] steps {step:,} -> {max_steps:,}, {tokens_per_step:,} tokens/step, "
          f"target ~{max_steps*tokens_per_step/1e9:.2f}B tokens")

    while step < max_steps:
        lr = get_lr(step, warmup, max_steps, tcfg["lr"], min_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(grad_accum):
            x, y = train_ds.get_batch(batch_size, device)
            if autocast_factory is not None:
                with autocast_factory():
                    _, loss, _ = model(x, y)
            else:
                _, loss, _ = model(x, y)
            loss = loss / grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if device.type == "xla":
                # Execute per micro-batch: otherwise XLA fuses all accum steps into
                # one graph and activation memory grows with grad_accum.
                mark_step(device)
            loss_accum += loss.item()

        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer_step(optimizer, device)
        mark_step(device)

        step += 1
        tokens_seen += tokens_per_step
        tokens_since_log += tokens_per_step

        if step % log_interval == 0:
            now = time.time()
            tok_s = tokens_since_log / max(now - t_log, 1e-9)
            elapsed = now - t_start
            steps_done = max(step - start_step, 1)
            eta = (max_steps - step) * (elapsed / steps_done)
            print(f"step {step:>6}/{max_steps}  loss {loss_accum:.4f}  lr {lr:.2e}  "
                  f"{tok_s/1000:.1f}k tok/s  {tokens_seen/1e6:.1f}M tok  "
                  f"elapsed {elapsed/60:.1f}m  eta {eta/60:.0f}m")
            tokens_since_log = 0
            t_log = now

        if step % eval_interval == 0:
            val_loss = evaluate(model, val_ds, batch_size, device, args.eval_batches)
            ppl = math.exp(min(val_loss, 20))
            bpb = bits_per_byte(val_loss, val_ds.n_tokens, val_bytes)
            print(f"  [eval] step {step} val_loss {val_loss:.4f} ppl {ppl:.2f} bpb {bpb:.4f}")
            with open(metrics_path, "a", newline="") as f:
                csv.writer(f).writerow([step, tokens_seen, f"{loss_accum:.4f}",
                                        f"{val_loss:.4f}", f"{bpb:.4f}", f"{lr:.6e}",
                                        f"{tokens_since_log/max(time.time()-t_log,1e-9):.0f}"])
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(out_dir / "best.pt", model, optimizer, step, tokens_seen, best_val, cfg)
                print(f"  [eval] new best checkpoint ({best_val:.4f})")

        if tokenizer is not None and step % sample_interval == 0:
            texts = sample(model, tokenizer, PROMPTS[:2], device, max_new_tokens=tcfg.get("sample_tokens", 100))
            with open(samples_path, "a") as f:
                f.write(f"\n===== step {step} | val_loss {best_val:.4f} =====\n")
                for t in texts:
                    f.write(t.strip() + "\n---\n")
            print(f"  [sample] wrote {len(texts)} samples -> {samples_path}")

        if step % ckpt_interval == 0:
            save_checkpoint(out_dir / "latest.pt", model, optimizer, step, tokens_seen, best_val, cfg)
            print(f"  [ckpt] saved latest.pt at step {step}")

        if args.max_hours and (time.time() - t_start) / 3600 >= args.max_hours:
            print(f"[train] time limit reached at step {step}; saving and stopping")
            break

    save_checkpoint(out_dir / "latest.pt", model, optimizer, step, tokens_seen, best_val, cfg)
    save_checkpoint(out_dir / "final.pt", model, optimizer, step, tokens_seen, best_val, cfg)
    if tokenizer is not None:
        texts = sample(model, tokenizer, PROMPTS, device, max_new_tokens=tcfg.get("sample_tokens", 120))
        with open(out_dir / "final_samples.txt", "w") as f:
            for t in texts:
                f.write(t.strip() + "\n---\n")
    print(f"[train] done at step {step:,} ({tokens_seen/1e6:.1f}M tokens), best val {best_val:.4f}")


if __name__ == "__main__":
    main()
