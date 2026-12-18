"""Two-GPU DDP smoke test for the Electron 100M config (synthetic tokens).

Launch inside a 2xT4 Kaggle session:
    python -m torch.distributed.run --standalone --nproc_per_node=1 scripts/ddp_smoke.py --tag single
    python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/ddp_smoke.py --tag ddp

It checks that NCCL/DDP initialises, parameters stay in sync across ranks, and
prints tokens/sec so we can compare 1xT4 vs 2xT4 before wiring DDP into train.py.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from electron.model import Electron, ModelConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/electron-100m.json")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()

    if "WORLD_SIZE" in os.environ:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world = 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "DDP smoke test expects CUDA T4 GPUs"

    torch.manual_seed(1234)  # identical model init on every rank
    cfg = json.loads(Path(args.config).read_text())
    mcfg = ModelConfig.from_dict(cfg["model"])
    tcfg = cfg["train"]
    model = Electron(mcfg).to(device)
    if world > 1:
        model = DDP(model, device_ids=[local_rank])
    params = model.num_parameters() if hasattr(model, "num_parameters") else model.module.num_parameters()

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.get("lr", 6e-4),
                            betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=tcfg.get("weight_decay", 0.1))
    scaler = torch.amp.GradScaler("cuda")
    seq_len = tcfg["seq_len"]
    batch = tcfg["batch_size"]
    accum = max(1, tcfg.get("grad_accum", 1) // world)
    tokens_per_step = batch * accum * seq_len * world
    # Different per-rank data streams (same model init, different batches).
    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + rank * 97)

    def one_step() -> None:
        opt.zero_grad(set_to_none=True)
        for i in range(accum):
            x = torch.randint(0, mcfg.vocab_size, (batch, seq_len), device=device,
                              dtype=torch.long, generator=gen)
            y = torch.randint(0, mcfg.vocab_size, (batch, seq_len), device=device,
                              dtype=torch.long, generator=gen)
            ctx = model.no_sync() if (world > 1 and i < accum - 1) else nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    _, loss, _ = model(x, y)
                scaler.scale(loss / accum).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(args.warmup):
        one_step()
    torch.cuda.synchronize()

    # Verify DDP actually kept the replicas identical after warmup steps.
    sync_diff = 0.0
    if world > 1:
        probe = next(model.parameters()).detach().float().flatten()[:4096].contiguous()
        gathered = [torch.empty_like(probe) for _ in range(world)]
        dist.all_gather(gathered, probe)
        sync_diff = max((g - gathered[0]).abs().max().item() for g in gathered)
        assert sync_diff < 1e-5, f"ranks diverged after DDP step: {sync_diff}"

    t0 = time.time()
    for _ in range(args.steps):
        one_step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    tok_s = args.steps * tokens_per_step / max(dt, 1e-9)
    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
    print(json.dumps({
        "tag": args.tag,
        "rank": rank,
        "world": world,
        "device": torch.cuda.get_device_name(device),
        "params": params,
        "tokens_per_step": tokens_per_step,
        "grad_accum_per_gpu": accum,
        "steps": args.steps,
        "seconds": round(dt, 2),
        "tok_per_s": round(tok_s, 1),
        "ms_per_step": round(1000 * dt / args.steps, 1),
        "max_mem_gb": round(mem_gb, 2),
        "sync_max_diff": round(sync_diff, 8),
    }), flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
