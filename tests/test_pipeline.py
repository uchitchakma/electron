"""Fast correctness checks (CPU, seconds). Run before burning GPU quota."""

import torch

from electron.model import ModelConfig, Electron
from electron.tokenizer import BPETokenizer

TEXT = (
    "Once upon a time, there was a little girl named Lily. She liked to play "
    "with her dog Max in the garden. One day, they found a big red ball. "
    "Lily said, \"Look, Max! A ball!\" and they played until the sun went down. "
    "Café, naïve, 日本語, emoji 🙂 — all bytes must survive the round trip.\n"
) * 20


def test_tokenizer_roundtrip():
    tok = BPETokenizer().train(TEXT, vocab_size=512, verbose=False)
    # Repetitive text runs out of mergeable pairs before the target, which is fine.
    assert 230 < tok.vocab_size <= 512, tok.vocab_size
    ids = tok.encode(TEXT[:400])
    assert tok.decode(ids) == TEXT[:400]
    # Any byte sequence must decode, even unseen text.
    weird = "ᚠᚢᚦ ᛇᛉ zzzzqqqq 1234567890 !!!"
    assert tok.decode(tok.encode(weird)) == weird
    # Special tokens survive.
    ids = tok.encode("<|user|>hi<|assistant|>yo<|end|>")
    assert tok.decode(ids) == "<|user|>hi<|assistant|>yo<|end|>"
    # Save/load is lossless.
    tok.save("/tmp/electron_tok.json")
    tok2 = BPETokenizer.load("/tmp/electron_tok.json")
    assert tok2.encode(TEXT[:200]) == tok.encode(TEXT[:200])


def _tiny_cfg(vocab=512):
    return ModelConfig(vocab_size=vocab, d_model=64, n_layers=2, n_heads=4,
                       n_kv_heads=2, d_ff=128, max_seq_len=64)


def test_forward_and_cache():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = Electron(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))

    logits, loss, _ = model(x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is None

    # Cached incremental decoding must match a full forward pass.
    full = model(x)[0][:, -1, :]
    caches = None
    for t in range(x.shape[1]):
        out, _, caches = model(x[:, t:t + 1], caches=caches, return_caches=True, pos_offset=t)
    assert torch.allclose(full, out[:, -1, :], atol=1e-4), (full - out[:, -1, :]).abs().max()

    # Generation grows the sequence and stays in-vocab.
    gen = model.generate(x[:1, :4], max_new_tokens=10, temperature=1.0, top_k=None, top_p=None)
    assert gen.shape == (1, 14)
    assert gen.max().item() < cfg.vocab_size


def test_one_step_learns():
    torch.manual_seed(0)
    cfg = _tiny_cfg(vocab=32)
    model = Electron(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 32, (4, 32))
    y = torch.roll(x, -1, dims=1)

    _, loss0, _ = model(x, y)
    for _ in range(10):
        opt.zero_grad()
        _, loss, _ = model(x, y)
        loss.backward()
        opt.step()
    _, loss1, _ = model(x, y)
    assert loss1.item() < loss0.item(), (loss0.item(), loss1.item())
    print(f"loss {loss0.item():.3f} -> {loss1.item():.3f}")


def test_param_count():
    cfg = ModelConfig(vocab_size=4096, d_model=512, n_layers=8, n_heads=8,
                      n_kv_heads=2, d_ff=1408, max_seq_len=512)
    n = Electron(cfg).num_parameters()
    print(f"25M config -> {n/1e6:.2f}M params")
    assert 20e6 < n < 30e6, n


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_forward_and_cache()
    test_one_step_learns()
    test_param_count()
    print("all checks passed")


def test_100m_config_parameter_count():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    cfg = json.loads((root / "configs/electron-100m.json").read_text())
    model = Electron(ModelConfig.from_dict(cfg["model"]))
    n = sum(p.numel() for p in model.parameters())
    assert 95e6 < n < 105e6, n
    assert cfg["model"]["vocab_size"] < 65536  # uint16 token files


def test_bits_per_byte():
    import math

    from electron.train import bits_per_byte

    # uniform 8-token vocab, loss ln(8), one token per 4 bytes -> 0.75 bits/byte
    assert abs(bits_per_byte(math.log(8), 100, 400) - 0.75) < 1e-9
    assert math.isnan(bits_per_byte(1.0, 0, 10))
    assert math.isnan(bits_per_byte(1.0, 10, 0))


def test_resume_checkpoint_roundtrip(tmp_path):
    from electron.train import load_checkpoint

    model = Electron(_tiny_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 512, (2, 8))
    _, loss, _ = model(x, x)
    loss.backward()
    opt.step()
    path = tmp_path / "latest.pt"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "step": 7, "tokens_seen": 1234, "best_val": 1.5,
                "config": {"model": {}, "train": {}}}, path)

    model2 = Electron(_tiny_cfg())
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    ck = load_checkpoint(path, model2, opt2, torch.device("cpu"))
    assert ck["step"] == 7
    assert len(opt2.state) == len(opt.state)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), model2.parameters()))
