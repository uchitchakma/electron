"""Low-communication distributed training (DiLoCo-style) for Electron.

Why: ordinary data-parallel training exchanges gradients every step, which needs
a fast local interconnect. DiLoCo instead lets each worker train H steps on its
own copy, then exchanges only the *weight difference* (one model-sized blob per
H steps). That tolerates slow links, so free machines on different networks can
cooperate.

Protocol:
  round r:  global checkpoint G_r
            each worker i: trains H_i steps from G_r -> G_i, submits
                           delta_i = G_i - G_r and its step count
            coordinator: pseudo_grad = sum(w_i * delta_i) / sum(w_i)
                         m = beta * m + pseudo_grad
                         G_{r+1} = G_r - outer_lr * (pseudo_grad + beta * m)
  (Nesterov outer momentum, as in Douillard et al. 2024.)

Usage:
  # coordinator initialises round 0 from an existing checkpoint
  python -m electron.diloco init --ckpt runs/electron-100m/latest.pt --out rounds/000

  # each worker (different machine/account/platform) trains and submits
  python -m electron.diloco worker --global rounds/000 --data data100m/train.bin \
      --out rounds/000 --worker-id colab-1 --steps 500

  # coordinator aggregates into the next round
  python -m electron.diloco coord --round rounds/000 --out rounds/001 \
      --outer-lr 0.7 --beta 0.9

Workers can run on Kaggle, Colab, a VPS or a laptop; they only need the round
directory (synced via GitHub, an HF dataset repo, or any shared folder).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .backends import autocast, mark_step, needs_scaler, optimizer_step, pick_device, verify_tpu_device
from .data import TokenDataset, shard_range
from .generate import load_model


# ------------------------------------------------------------------ algorithms
def state_delta(after: dict, before: dict) -> dict:
    """after - before, in float32 (a worker's contribution)."""
    return {k: after[k].float() - before[k].float() for k in before}


def apply_delta(before: dict, delta: dict) -> dict:
    return {k: before[k] + delta[k] for k in before}


def weighted_average(deltas: list[dict], weights: list[float]) -> dict:
    """Average worker deltas, weighted by their step counts."""
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    out = {}
    for k in deltas[0]:
        acc = torch.zeros_like(deltas[0][k], dtype=torch.float32)
        for d, w in zip(deltas, weights):
            acc += d[k].float() * (w / total)
        out[k] = acc
    return out


def warmup_lr(step: int, steps: int, base_lr: float, warmup_frac: float = 0.1) -> float:
    """Linear warmup then constant: avoids destabilising a mid-training checkpoint."""
    warmup = max(1, int(steps * warmup_frac))
    return base_lr * min(1.0, (step + 1) / warmup)


def effective_weight(steps: int, worker_round: int, current_round: int,
                     stale_decay: float = 1.0) -> float:
    """Down-weight late workers instead of dropping them."""
    staleness = max(0, current_round - worker_round)
    return float(steps) * (stale_decay ** staleness)


def quantize_delta(delta: dict, residual: dict | None = None) -> tuple[dict, dict, dict]:
    """Int8 symmetric quantization with error feedback.

    Returns (quantized, scales, new_residual). The residual is the part the
    int8 grid could not represent; it is added to that worker's next delta.
    """
    q, scales, new_residual = {}, {}, {}
    for k, v in delta.items():
        v = v.float() + (residual.get(k) if residual and k in residual else 0)
        scale = (v.abs().max() / 127.0).clamp_min(1e-8)
        qi = torch.clamp(torch.round(v / scale), -127, 127).to(torch.int8)
        q[k] = qi
        scales[k] = scale
        new_residual[k] = v - qi.float() * scale
    return q, scales, new_residual


def dequantize_delta(q: dict, scales: dict) -> dict:
    return {k: q[k].float() * scales[k] for k in q}


def ema_update(prev: dict | None, new: dict, decay: float) -> dict:
    """Exponential moving average of checkpoints (variance reduction across rounds)."""
    if prev is None or decay <= 0:
        return {k: v.clone() for k, v in new.items()}
    return {k: (decay * prev[k].float() + (1.0 - decay) * new[k].float()).to(new[k].dtype)
            for k in new}


def _eval_state(state: dict, cfg: dict, val_data: str, seq_len: int, batches: int,
                device: str = "cpu", batch_size: int = 8) -> float:
    """Held-out loss of a candidate global state (for the validation gate)."""
    from .model import Electron, ModelConfig

    model = Electron(ModelConfig.from_dict(cfg["model"]))
    model.load_state_dict(state)
    model.to(device).eval()
    ds = TokenDataset(val_data, seq_len)
    gen = torch.Generator().manual_seed(1234)
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            x, y = ds.get_batch(batch_size, device, generator=gen)
            _, loss, _ = model(x, y)
            losses.append(loss.item())
    return sum(losses) / len(losses)



def outer_step(global_state: dict, pseudo_grad: dict, momentum: dict | None,
               outer_lr: float, beta: float = 0.9) -> tuple[dict, dict]:
    """Nesterov-momentum outer optimizer step (one per round).

    Worker deltas are already descent *updates*, so the server adds them.
    """
    momentum = momentum or {}
    new_momentum, new_state = {}, {}
    for k, p in global_state.items():
        g = pseudo_grad.get(k, torch.zeros_like(p, dtype=torch.float32)).float()
        m = beta * momentum.get(k, torch.zeros_like(g)) + g
        new_momentum[k] = m
        direction = g + beta * m
        new_state[k] = (p.float() + outer_lr * direction).to(p.dtype)
    return new_state, new_momentum


# ------------------------------------------------------------------ round files
def init_round(ckpt: str | Path, out: str | Path) -> dict:
    """Start round 0 from a normal Electron checkpoint."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    torch.save({"model": ck["model"], "config": ck["config"]}, out / "global.pt")
    meta = {"round": 0, "step": int(ck.get("step", 0)),
            "tokens_seen": int(ck.get("tokens_seen", 0)), "workers": []}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[diloco] round 0 -> {out} (step {meta['step']:,})")
    return meta


def load_round(round_dir: str | Path) -> tuple[dict, dict, dict]:
    round_dir = Path(round_dir)
    ck = torch.load(round_dir / "global.pt", map_location="cpu", weights_only=False)
    meta = json.loads((round_dir / "meta.json").read_text())
    return ck["model"], ck["config"], meta


def worker_train(global_dir: str | Path, data: str, out: str | Path, worker_id: str = "w0",
                 steps: int = 500, batch_size: int = 8, seq_len: int = 512,
                 lr: float = 3e-4, device: str = "auto", seed: int = 0,
                 shard_index: int = 0, num_shards: int = 1) -> dict:
    """Train `steps` steps from the round's global weights and submit a delta."""
    global_dir, out = Path(global_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev = verify_tpu_device(pick_device(device))
    before, cfg, meta = load_round(global_dir)
    model, _ = load_model(global_dir / "global.pt", torch.device("cpu"))
    model.to(dev).train()
    total = Path(data).stat().st_size // 2  # uint16 tokens
    start, end = shard_range(total, shard_index, num_shards)
    ds = TokenDataset(data, seq_len, start=start, end=end)
    print(f"[diloco] {worker_id}: data shard {shard_index}/{num_shards} "
          f"[{start/1e6:.1f}M : {end/1e6:.1f}M tokens]")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    torch.manual_seed(seed)
    tokens = 0
    first_loss = last_loss = None
    t0 = time.time()
    for i in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_lr(i, steps, lr)
        x, y = ds.get_batch(batch_size, dev)
        with autocast(dev):
            _, loss, _ = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer_step(opt, dev)
        mark_step(dev)
        if i == 0:
            first_loss = float(loss.detach())
        last_loss = loss.detach()
        tokens += x.numel()
    after = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    delta = state_delta(after, before)
    torch.save(delta, out / f"delta_{worker_id}.pt")
    info = {"worker": worker_id, "round": int(meta.get("round", 0)),
            "steps": steps, "tokens": tokens,
            "loss_first": first_loss,
            "loss_last": float(last_loss) if last_loss is not None else None,
            "seconds": round(time.time() - t0, 1), "device": str(dev)}
    (out / f"worker_{worker_id}.json").write_text(json.dumps(info, indent=2))
    print(f"[diloco] {worker_id}: {steps} steps, {tokens/1e6:.2f}M tokens, "
          f"loss {first_loss:.4f} -> {float(last_loss):.4f} -> delta saved")
    return info


def coord(round_dir: str | Path, out: str | Path, outer_lr: float = 0.7,
          beta: float = 0.9, stale_decay: float = 1.0, compress: bool = False,
          val_data: str | None = None, val_batches: int = 10,
          seq_len: int | None = None, device: str = "cpu",
          ema_decay: float = 0.0) -> dict:
    """Aggregate all submitted deltas and write the next global round.

    Optional hardening:
      stale_decay  down-weight workers that started from older rounds
      compress     int8 delta compression with per-worker error feedback
      val_data     accept the outer step only if held-out loss improves
    """
    round_dir, out = Path(round_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    global_state, cfg, meta = load_round(round_dir)
    current_round = int(meta.get("round", 0))

    deltas, weights, workers = [], [], []
    for f in sorted(round_dir.glob("delta_*.pt")):
        wid = f.stem.removeprefix("delta_")
        info_path = round_dir / f"worker_{wid}.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        delta = torch.load(f, map_location="cpu", weights_only=False)
        if compress:
            residual_path = round_dir / f"residual_{wid}.pt"
            residual = torch.load(residual_path, map_location="cpu", weights_only=False) if residual_path.exists() else None
            q, scales, new_residual = quantize_delta(delta, residual)
            torch.save(new_residual, out / f"residual_{wid}.pt")
            delta = dequantize_delta(q, scales)
            if residual:  # the residual was added before quantizing: subtract it back
                delta = {k: delta[k] - residual.get(k, 0) for k in delta}
            info["compressed"] = True
        weight = effective_weight(int(info.get("steps", 1)),
                                  int(info.get("round", current_round)),
                                  current_round, stale_decay)
        info["effective_weight"] = round(weight, 3)
        deltas.append(delta)
        weights.append(weight)
        workers.append(info)
    if not deltas:
        raise FileNotFoundError(f"no delta_*.pt files in {round_dir}")

    pseudo_grad = weighted_average(deltas, weights)
    mom_path = round_dir / "momentum.pt"
    momentum = torch.load(mom_path, map_location="cpu", weights_only=False) if mom_path.exists() else None
    new_state, new_momentum = outer_step(global_state, pseudo_grad, momentum, outer_lr, beta)

    accepted, outer_lr_used = True, outer_lr
    old_val = new_val = None
    if val_data:
        seq_len = seq_len or int(cfg.get("train", {}).get("seq_len", 512))
        old_val = _eval_state(global_state, cfg, val_data, seq_len, val_batches, device)
        new_val = _eval_state(new_state, cfg, val_data, seq_len, val_batches, device)
        if new_val > old_val:  # one retry at half the outer LR
            outer_lr_used = outer_lr / 2
            retry, retry_momentum = outer_step(global_state, pseudo_grad, momentum,
                                              outer_lr_used, beta)
            retry_val = _eval_state(retry, cfg, val_data, seq_len, val_batches, device)
            if retry_val <= old_val:
                new_state, new_momentum, new_val = retry, retry_momentum, retry_val
            else:
                new_state, new_momentum, accepted = global_state, momentum, False
                new_val = retry_val

    torch.save({"model": new_state, "config": cfg}, out / "global.pt")
    if accepted:
        torch.save(new_momentum, out / "momentum.pt")
    ema_val = None
    if ema_decay > 0:
        ema_path = round_dir / "ema.pt"
        ema_prev = torch.load(ema_path, map_location="cpu", weights_only=False) if ema_path.exists() else None
        ema = ema_update(ema_prev, new_state, ema_decay)
        torch.save(ema, out / "ema.pt")
        if val_data:
            ema_val = _eval_state(ema, cfg, val_data, seq_len, val_batches, device)
            print(f"[diloco] ema val {ema_val:.4f} (decay {ema_decay})")
    tokens = sum(int(w.get("tokens", 0)) for w in workers)
    new_meta = {"round": current_round + 1,
                "step": int(meta.get("step", 0)) + sum(int(w.get("steps", 0)) for w in workers),
                "tokens_seen": int(meta.get("tokens_seen", 0)) + tokens,
                "workers": workers, "accepted": accepted,
                "outer_lr": outer_lr_used, "beta": beta, "stale_decay": stale_decay,
                "val_before": old_val, "val_after": new_val, "ema_val": ema_val}
    (out / "meta.json").write_text(json.dumps(new_meta, indent=2))
    print(f"[diloco] round {new_meta['round']} -> {out} "
          f"({len(deltas)} workers, {tokens/1e6:.2f}M tokens, step {new_meta['step']:,}, "
          f"accepted={accepted}"
          + (f", val {old_val:.4f} -> {new_val:.4f}" if old_val is not None else "") + ")")
    return new_meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("init", help="start round 0 from an Electron checkpoint")
    i.add_argument("--ckpt", required=True)
    i.add_argument("--out", required=True)

    w = sub.add_parser("worker", help="train H steps and submit a delta")
    w.add_argument("--global", dest="global_dir", required=True)
    w.add_argument("--data", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--worker-id", default="w0")
    w.add_argument("--steps", type=int, default=500)
    w.add_argument("--batch-size", type=int, default=8)
    w.add_argument("--seq-len", type=int, default=512)
    w.add_argument("--lr", type=float, default=3e-4)
    w.add_argument("--device", default="auto")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--shard-index", type=int, default=0)
    w.add_argument("--num-shards", type=int, default=1)

    c = sub.add_parser("coord", help="aggregate a round into the next global checkpoint")
    c.add_argument("--round", dest="round_dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--outer-lr", type=float, default=0.7)
    c.add_argument("--beta", type=float, default=0.9)
    c.add_argument("--stale-decay", type=float, default=1.0, help="<1 down-weights late workers")
    c.add_argument("--compress", action="store_true", help="int8 deltas with error feedback")
    c.add_argument("--val-data", default=None, help="token file for the validation gate")
    c.add_argument("--val-batches", type=int, default=10)
    c.add_argument("--seq-len", type=int, default=None)
    c.add_argument("--device", default="cpu")
    c.add_argument("--ema-decay", type=float, default=0.0, help="EMA of global weights (e.g. 0.6)")

    a = ap.parse_args()
    if a.cmd == "init":
        init_round(a.ckpt, a.out)
    elif a.cmd == "worker":
        worker_train(a.global_dir, a.data, a.out, a.worker_id, a.steps, a.batch_size,
                     a.seq_len, a.lr, a.device, a.seed, a.shard_index, a.num_shards)
    else:
        coord(a.round_dir, a.out, a.outer_lr, a.beta, a.stale_decay, a.compress,
              a.val_data, a.val_batches, a.seq_len, a.device, a.ema_decay)


if __name__ == "__main__":
    main()
