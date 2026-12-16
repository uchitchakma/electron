# Electron-Coder-1.7B — Model Card

## What it is

A 1.7B-parameter coding/agentic assistant, produced by **LoRA supervised fine-tuning of
Qwen3-1.7B** on a curated 13k-conversation mix of agentic coding trajectories, tool-calling
dialogs, competitive-programming reasoning and general reasoning traces.

This is the **fine-tune track** of the Electron project. It is *not* the from-scratch model;
the from-scratch model is `Electron-25M` (24.65M params, TinyStories). Both live in the same
repository, and their claims are kept separate.

## Model details

| | |
|---|---|
| Base | Qwen3-1.7B (Apache-2.0) |
| Parameters | 1.72B base + 17.4M LoRA (merged into the final weights) |
| Fine-tuning | LoRA rank 16, alpha 32, dropout 0.05, all 7 projection matrices |
| Precision | fp16 training (GradScaler), merged fp16, exported to GGUF |
| Context | 4,096 tokens recommended |
| Chat format | ChatML: `<\|im_start\|>role\ncontent<\|im_end\|>` |
| Training data | 13,165 conversations (12,685 train / 391 val) |
| Sources | thoughtworks/agentic-coding-trajectories, NousResearch/hermes-function-calling-v1, nvidia/OpenCodeReasoning-2 (Python), open-thoughts/OpenThoughts-114k |
| Training compute | 1× Tesla T4 (Kaggle), ~26M tokens, 1,584 steps |

## Intended use

- Local, low-RAM coding assistant (Q4_K_M ≈ 1.1 GB; ~1.5–2 GB RAM at 4k context)
- Tool/function calling in an OpenAI-compatible loop
- Short agentic coding tasks: read code, propose edits, explain bugs
- A drop-in model for OpenCode via `deploy/serve.py`

## Uncensored variant

A refusal-ablated ("abliterated") build is produced by `electron/ablate.py`: the merged
fine-tune is run on AdvBench vs. Alpaca prompts, a per-layer refusal direction is extracted
from the residual stream, and the attention/MLP output projections plus embeddings are
orthogonalised against it (Arditi et al., 2024 — no retraining). Refusal rate on held-out
harmful prompts is measured before/after and exported alongside the merged model as
`electron-coder-1.7b-uncensored-Q4_K_M.gguf`.

Caveat: this removes the learned refusal direction, not the model's knowledge or all refusal
behaviour. Strong ablation can reduce coding/reasoning quality; the same 12-task code
benchmark is run on the uncensored build to make any regression visible. Use it only for
lawful work.

## Limitations

- **Not** a frontier model: weaker than 7B–30B models on hard reasoning and long-horizon tasks.
- Trained mostly on Python; other languages are supported but less tuned.
- SFT only — no RLHF/DPO, so it can be overconfident or verbose.
- 4k context; long repositories must be chunked.
- Synthetic SFT data can contain incorrect solutions; always run the code.

## How it was trained

```
Qwen3-1.7B (frozen)
   + LoRA on q,k,v,o,gate,up,down
   + ChatML rendering, assistant-only loss
   + 2 epochs, lr 1e-4, cosine, warmup 3%, fp16
   -> adapter -> merge_and_unload() -> fp16 weights
   -> GGUF f16 -> GGUF Q4_K_M
```

See `electron/sft.py`, `scripts/build_sft_data.py`, and the `Track 2` section of the README.

## License

The fine-tuning code and data pipeline in this repository are MIT. The base model is
Qwen3-1.7B (Apache-2.0); the SFT datasets keep their original licenses (see each dataset card).
