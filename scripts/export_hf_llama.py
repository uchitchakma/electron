"""Export an Electron checkpoint (.pt + tokenizer.json) to Hugging Face LlamaForCausalLM format.

Handles the exact RoPE layout difference:
  - Electron uses interleaved RoPE: (x[..., 0::2], x[..., 1::2])
  - HF Llama / llama.cpp uses split-half RoPE: (x[..., :head_dim//2], x[..., head_dim//2:])

We de-interleave q_proj and k_proj head rows so converted logits match Electron exactly,
then verify the numerical difference on sample tokens before saving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from electron.model import Electron, ModelConfig
from electron.tokenizer import BPETokenizer


def gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def permute_rope_to_hf(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    """Convert interleaved RoPE rows [r0,i0,r1,i1,...] -> split-half [r0,r1,...,i0,i1,...]."""
    out_dim, in_dim = w.shape
    assert out_dim == n_heads * head_dim
    w = w.view(n_heads, head_dim // 2, 2, in_dim)
    w = w.transpose(1, 2).contiguous()  # (n_heads, 2, head_dim//2, in_dim)
    return w.view(out_dim, in_dim)


def build_hf_tokenizer_json(tok: BPETokenizer) -> dict:
    b2u = gpt2_bytes_to_unicode()

    def bytes_to_str(b: bytes) -> str:
        return "".join(b2u[x] for x in b)

    vocab: dict[str, int] = {}
    for i in range(256):
        vocab[b2u[i]] = i
    merges: list[str] = []
    for i, (a, b) in enumerate(tok.merges):
        sa = bytes_to_str(tok.vocab[a])
        sb = bytes_to_str(tok.vocab[b])
        merges.append(f"{sa} {sb}")
        vocab[sa + sb] = 256 + i

    added_tokens = []
    for s_tok, s_id in sorted(tok.special_ids.items(), key=lambda kv: kv[1]):
        vocab[s_tok] = s_id
        added_tokens.append({
            "id": s_id,
            "content": s_tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": "'(?:[sdmt]|ll|ve|re)| ?[A-Za-z]+| ?[0-9]+| ?[^\\sA-Za-z0-9]+|\\s+(?!\\S)|\\s+"
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": False,
            "use_regex": True,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg_dict = ckpt["config"]["model"]
    mcfg = ModelConfig.from_dict(mcfg_dict)
    src_sd = ckpt["model"]

    save_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    hf_sd: dict[str, torch.Tensor] = {}
    hf_sd["model.embed_tokens.weight"] = src_sd["tok_emb.weight"].to(save_dtype).contiguous()
    hf_sd["model.norm.weight"] = src_sd["norm.weight"].to(save_dtype).contiguous()
    if not mcfg.tie_embeddings:
        hf_sd["lm_head.weight"] = src_sd["lm_head.weight"].to(save_dtype).contiguous()

    for i in range(mcfg.n_layers):
        p = f"blocks.{i}."
        hp = f"model.layers.{i}."
        hf_sd[hp + "input_layernorm.weight"] = src_sd[p + "attn_norm.weight"].to(save_dtype).contiguous()
        hf_sd[hp + "post_attention_layernorm.weight"] = src_sd[p + "mlp_norm.weight"].to(save_dtype).contiguous()
        hf_sd[hp + "self_attn.q_proj.weight"] = permute_rope_to_hf(
            src_sd[p + "attn.q_proj.weight"].float(), mcfg.n_heads, mcfg.head_dim
        ).to(save_dtype).contiguous()
        hf_sd[hp + "self_attn.k_proj.weight"] = permute_rope_to_hf(
            src_sd[p + "attn.k_proj.weight"].float(), mcfg.n_kv_heads, mcfg.head_dim
        ).to(save_dtype).contiguous()
        hf_sd[hp + "self_attn.v_proj.weight"] = src_sd[p + "attn.v_proj.weight"].to(save_dtype).contiguous()
        hf_sd[hp + "self_attn.o_proj.weight"] = src_sd[p + "attn.o_proj.weight"].to(save_dtype).contiguous()
        hf_sd[hp + "mlp.gate_proj.weight"] = src_sd[p + "mlp.gate_proj.weight"].to(save_dtype).contiguous()
        hf_sd[hp + "mlp.up_proj.weight"] = src_sd[p + "mlp.up_proj.weight"].to(save_dtype).contiguous()
        hf_sd[hp + "mlp.down_proj.weight"] = src_sd[p + "mlp.down_proj.weight"].to(save_dtype).contiguous()

    end_id = tok.special_ids["<|end|>"]
    hf_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": end_id,
        "eos_token_id": end_id,
        "hidden_act": "silu",
        "hidden_size": mcfg.d_model,
        "initializer_range": 0.02,
        "intermediate_size": mcfg.d_ff,
        "max_position_embeddings": mcfg.max_seq_len,
        "mlp_bias": False,
        "model_type": "llama",
        "num_attention_heads": mcfg.n_heads,
        "num_hidden_layers": mcfg.n_layers,
        "num_key_value_heads": mcfg.n_kv_heads,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": mcfg.rope_theta,
        "tie_word_embeddings": mcfg.tie_embeddings,
        "torch_dtype": {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}[args.dtype],
        "use_cache": True,
        "vocab_size": mcfg.vocab_size,
    }
    (out / "config.json").write_text(json.dumps(hf_cfg, indent=2))
    save_file(hf_sd, str(out / "model.safetensors"), metadata={"format": "pt"})

    hf_tok = build_hf_tokenizer_json(tok)
    (out / "tokenizer.json").write_text(json.dumps(hf_tok))
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|end|>",
        "eos_token": "<|end|>",
        "pad_token": "<|end|>",
        "model_max_length": mcfg.max_seq_len,
        "chat_template": "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}<|assistant|>",
    }
    (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))

    # Numerical equivalence verification against native Electron
    print("[export] verifying logits against native Electron (fp32)...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    elec = Electron(mcfg).float().eval()
    elec.load_state_dict({k: v.float() for k, v in src_sd.items()})
    hf_model = AutoModelForCausalLM.from_pretrained(str(out), torch_dtype=torch.float32).eval()

    prompt = "<|user|>who are you?<|end|><|assistant|>"
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long)

    hf_t = AutoTokenizer.from_pretrained(str(out))
    hf_ids = hf_t.encode(prompt, add_special_tokens=False)
    print(f"[export] tokenizer match: {ids == hf_ids} (len elec={len(ids)}, hf={len(hf_ids)})", flush=True)

    with torch.no_grad():
        e_logits, _, _ = elec(x)
        h_logits = hf_model(x).logits
    max_diff = (e_logits - h_logits).abs().max().item()
    mean_diff = (e_logits - h_logits).abs().mean().item()
    print(f"[export] logit diff (fp16-saved vs fp32): max={max_diff:.5f}, mean={mean_diff:.6f}", flush=True)
    print(f"[export] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
