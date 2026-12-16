"""Load a trained checkpoint and generate text from a prompt."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import ModelConfig, Electron
from .tokenizer import BPETokenizer


def load_model(ckpt_path: str | Path, device: torch.device) -> tuple[Electron, dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = Electron(ModelConfig.from_dict(cfg["model"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--prompt", default="Once upon a time,")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else
        "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    )
    tok = BPETokenizer.load(args.tokenizer)
    model, ckpt = load_model(args.ckpt, device)
    print(f"[generate] step={ckpt['step']:,} tokens_seen={ckpt['tokens_seen']/1e6:.1f}M "
          f"best_val={ckpt.get('best_val', float('nan')):.4f}")

    ids = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    print("\n" + tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
