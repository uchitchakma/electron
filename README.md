# Electron

A language model built **from scratch**: tokenizer, transformer architecture, data
pipeline and training loop — no `transformers`, no `tokenizers`, no training framework.
Everything is plain PyTorch and NumPy, written to be read.

The goal is to experience the *whole* pipeline used by real labs (DeepSeek, Meta, etc.)
at a scale one person can actually run on free Kaggle GPUs, and to show every stage
honestly rather than hiding behind a fine-tune.

## What is in the box

| Stage | File | What it does |
|---|---|---|
| Tokenizer | `electron/tokenizer.py` | Byte-level BPE trained from scratch (4,096 tokens) |
| Model | `electron/model.py` | Llama/DeepSeek-style decoder: RMSNorm, RoPE, SwiGLU, grouped-query attention, KV cache |
| Data | `electron/data.py` | Parallel tokenization into flat `uint16` token files |
| Training | `electron/train.py` | Resumable loop (checkpoint/resume), cosine LR + warmup, AMP, eval, sample logging |
| Generation | `electron/generate.py` | Top-k / top-p sampling from a checkpoint |
| Tests | `tests/test_pipeline.py` | Correctness checks: tokenizer round-trip, cache consistency, learning step |

## Model configurations

| Config | Params | Where it runs | Status |
|---|---|---|---|
| `configs/electron-25m.json` | 24.65M | Kaggle T4 ×2 (1 GPU used) | **Training run** |
| `configs/smoke-1m.json` | ~0.3M | CPU, seconds | For code checks |
| `configs/electron-8b.json` | ~8B | Multi-GPU rental (not free compute) | Scaling target |

### Why not 8B from scratch on Kaggle?
- Training an 8B model Chinchilla-optimally needs ~20× params = **~160B tokens**.
- FLOPs ≈ `6 × 8e9 × 160e9 = 7.7e21`. At a realistic ~30 TFLOPS from two T4s that is
  **~71,000 wall-hours (8+ years continuous)**, before Kaggle's ~30h/week quota.
- Memory: bf16 weights + grads + AdamW fp32 states + fp32 master weights ≈ **128 GB**
  before activations; Kaggle T4s have 16 GB each.
- Free giant datasets (FineWeb 15T tokens, The Pile 800GB) also exceed Kaggle's disk/time.
- For reference DeepSeek-V3: 671B-parameter MoE, 14.8T tokens, **2.788M H800 GPU-hours**.

So the honest path is: build and train a real small model end-to-end on Kaggle, then scale
the *same code* (and the same pipeline) as compute becomes available.

## The pipeline (what happens on Kaggle)

1. **Download** TinyStories v2 (GPT-4-cleaned short stories, ~2.2 GB train + 22 MB val).
2. **Train tokenizer**: 4,096-token byte-level BPE on a 40 MB sample.
3. **Tokenize** the corpus into `train.bin` / `val.bin` (~560M tokens, uint16).
4. **Pretrain** the 24.65M model (~14,000 steps × 32,768 tokens ≈ 459M tokens):
   next-token prediction, AdamW, warmup + cosine LR, gradient clipping.
5. **Evaluate** validation loss/perplexity every 500 steps and log sample generations.
6. **Outputs**: checkpoints (`latest.pt`, `best.pt`, `final.pt`), `metrics.csv`,
   `samples.txt` (watch it go from noise to stories), `final_samples.txt`.

## Running it yourself

```bash
uv venv --python 3.12 .venv && uv pip install torch numpy tqdm kaggle
PYTHONPATH=. .venv/bin/python tests/test_pipeline.py
PYTHONPATH=. .venv/bin/python scripts/build_kaggle.py
.venv/bin/kaggle datasets create -p kaggle/dataset --dir-mode zip
.venv/bin/kaggle kernels push -p kaggle/kernel --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels status uchitchakma/electron-train-25m
.venv/bin/kaggle kernels output uchitchakma/electron-train-25m -p kaggle_output
```

## Roadmap (when there is compute)

1. Scale to 60M–350M on a larger corpus slice (same code).
2. Add code data (e.g. StarCoder/Python subsets) — multi-domain pretraining.
3. Instruction tuning stage (`sft.py`) with a chat template → a tiny assistant.
4. Long-context extension, GQA/MLA ablations, better data dedup.
5. Eventually: fine-tune an 8B open model for coding agents (Phase 2) while the from-scratch
   model stays the learning backbone.
