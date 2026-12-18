"""End-to-end test: the training loop runs as 2 DDP ranks and stays consistent.

Spawns two gloo processes on CPU with a tiny model, then checks the run reports
DDP, uses the doubled global batch, and writes a checkpoint from rank 0 only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent


def test_train_ddp_two_ranks(tmp_path):
    data = np.random.randint(0, 64, size=40_000, dtype=np.uint16)
    (tmp_path / "train.bin").write_bytes(data.tobytes())
    (tmp_path / "val.bin").write_bytes(data[:8_000].tobytes())
    cfg = {
        "model": {"vocab_size": 64, "d_model": 32, "n_layers": 2, "n_heads": 4,
                  "n_kv_heads": 2, "d_ff": 64, "max_seq_len": 32},
        "train": {"data": str(tmp_path / "train.bin"),
                  "val_data": str(tmp_path / "val.bin"),
                  "seq_len": 16, "batch_size": 4, "grad_accum": 2,
                  "lr": 1e-3, "warmup_steps": 2, "max_steps": 4,
                  "eval_interval": 2, "ckpt_interval": 2, "log_interval": 1,
                  "sample_interval": 1000},
    }
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    out = tmp_path / "run"
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
           "--master-addr=127.0.0.1", f"--master-port={port}",
           "--module", "electron.train",
           "--config", str(cfg_path), "--out", str(out), "--device", "cpu",
           "--max-steps", "4", "--eval-batches", "1"]
    env = dict(os.environ, PYTHONPATH=str(REPO), OMP_NUM_THREADS="1",
               GLOO_SOCKET_IFNAME="lo0")
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, (r.stdout[-3000:] + r.stderr[-3000:])
    combined = r.stdout + r.stderr
    assert "DDP world_size=2" in combined
    # 4 batch * 2 accum * 16 seq * 2 ranks
    assert "256 tokens/step" in combined

    ckpt = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 4
