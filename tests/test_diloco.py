"""Checks for the DiLoCo core (fast, CPU only)."""

from pathlib import Path

import numpy as np
import torch

from electron.diloco import coord, init_round, outer_step, state_delta, weighted_average, worker_train
from electron.model import ModelConfig, Electron


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=300, d_model=64, n_layers=2, n_heads=4,
                       n_kv_heads=2, d_ff=128, max_seq_len=64)


def _tiny_ckpt(dirpath: Path) -> Path:
    torch.manual_seed(0)
    model = Electron(_tiny_cfg())
    ckpt = {
        "model": model.state_dict(),
        "config": {"model": {"vocab_size": 300, "d_model": 64, "n_layers": 2, "n_heads": 4,
                             "n_kv_heads": 2, "d_ff": 128, "max_seq_len": 64,
                             "rope_theta": 10000.0, "tie_embeddings": True}},
        "step": 1000, "tokens_seen": 32_768_000, "best_val": 2.0,
    }
    path = dirpath / "latest.pt"
    torch.save(ckpt, path)
    return path


def _tokens(dirpath: Path, n: int = 4000) -> Path:
    rng = np.random.default_rng(0)
    path = dirpath / "train.bin"
    rng.integers(0, 300, n, dtype=np.uint16).tofile(path)
    return path


def test_weighted_average_is_exact():
    a = {"w": torch.tensor([1.0, 2.0])}
    b = {"w": torch.tensor([3.0, 4.0])}
    out = weighted_average([a, b], [1.0, 3.0])
    assert torch.allclose(out["w"], torch.tensor([2.5, 3.5]))


def test_outer_step_nesterov_first_step():
    p = {"w": torch.zeros(2)}
    g = {"w": torch.tensor([1.0, -1.0])}
    new, mom = outer_step(p, g, None, outer_lr=0.1, beta=0.9)
    # deltas are updates: first step adds 0.1 * (g + beta*m) = 0.1 * 1.9 * g
    assert torch.allclose(new["w"], 0.1 * 1.9 * g["w"])
    assert torch.allclose(mom["w"], g["w"])


def test_state_delta_roundtrip():
    before = {"w": torch.tensor([1.0, 2.0])}
    after = {"w": torch.tensor([1.5, 1.0])}
    d = state_delta(after, before)
    assert torch.allclose(before["w"] + d["w"], after["w"])


def test_worker_and_coordinator_roundtrip(tmp_path):
    ckpt = _tiny_ckpt(tmp_path)
    data = _tokens(tmp_path)
    r0 = tmp_path / "round0"
    meta = init_round(ckpt, r0)
    assert meta["step"] == 1000

    for wid, seed in (("fast", 0), ("slow", 1)):
        worker_train(r0, str(data), r0, worker_id=wid, steps=3, batch_size=2,
                     seq_len=32, lr=1e-3, device="cpu", seed=seed)

    r1 = tmp_path / "round1"
    new_meta = coord(r0, r1, outer_lr=0.5, beta=0.9)
    assert new_meta["round"] == 1
    assert new_meta["step"] == 1006
    assert (r1 / "global.pt").exists()
    assert (r1 / "momentum.pt").exists()

    g0 = torch.load(r0 / "global.pt", map_location="cpu", weights_only=False)["model"]
    g1 = torch.load(r1 / "global.pt", map_location="cpu", weights_only=False)["model"]
    assert any(not torch.equal(g0[k], g1[k]) for k in g0)
    assert all(torch.isfinite(g1[k]).all() for k in g1)


def test_effective_weight_decays_with_staleness():
    from electron.diloco import effective_weight

    assert effective_weight(500, 3, 3) == 500.0
    assert effective_weight(500, 3, 5, stale_decay=0.5) == 125.0
    assert effective_weight(500, 5, 3, stale_decay=0.5) == 500.0  # future round: no bonus


def test_int8_delta_compression_error_feedback():
    from electron.diloco import dequantize_delta, quantize_delta

    torch.manual_seed(0)
    delta = {"w": torch.randn(64) * 0.01}
    q, scales, residual = quantize_delta(delta)
    approx = dequantize_delta(q, scales)
    assert q["w"].dtype == torch.int8
    err = (delta["w"] - approx["w"]).abs().max()
    assert err < 0.01 / 50  # within one int8 grid step
    # A second pass feeds the residual forward; reconstruction subtracts it back,
    # so the error stays within one int8 grid step of the new scale.
    q2, s2, _ = quantize_delta(delta, residual)
    err2 = (delta["w"] - (dequantize_delta(q2, s2)["w"] - residual["w"])).abs().max()
    assert err2 <= s2["w"].item() + 1e-9


def test_ema_update():
    from electron.diloco import ema_update

    a = {"w": torch.tensor([1.0, 2.0])}
    b = {"w": torch.tensor([3.0, 6.0])}
    assert torch.allclose(ema_update(None, a, 0.6)["w"], a["w"])
    out = ema_update(a, b, 0.5)
    assert torch.allclose(out["w"], torch.tensor([2.0, 4.0]))


def test_warmup_lr():
    from electron.diloco import warmup_lr

    assert warmup_lr(0, 100, 1e-3) == 1e-4   # 10-step warmup
    assert warmup_lr(9, 100, 1e-3) == 1e-3
    assert warmup_lr(50, 100, 1e-3) == 1e-3
    assert warmup_lr(0, 5, 1e-3) == 1e-3     # at least one warmup step
