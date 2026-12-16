# Electron training log

Every training run, in order. Model artifacts live in `runs/` (gitignored); this log records
what was trained, on what, and what it achieved.

## Run 1 — Electron-25M (from scratch)

| | |
|---|---|
| Date | 2026-12-16 |
| Model | `configs/electron-25m.json` — 24.65M params, 8 layers, 512 width, 8 heads, 2 KV heads, 4,096 vocab, 512 ctx |
| Data | TinyStories v2 (GPT-4 cleaned): 564.4M train / 5.7M val tokens |
| Hardware | 1× Kaggle Tesla T4, fp16 + GradScaler |
| Schedule | 14,000 steps × 32,768 tokens = 458.8M tokens, AdamW, cosine LR, warmup 200 |
| Throughput | ~49k tokens/s |
| Wall clock | ~2.5 h |
| Results | best val_loss **1.1526** (perplexity **3.17**); step 1,000 was 1.6474 (ppl 5.19) |
| Artifacts | `runs/electron-25m/{best,final,latest}.pt`, `tokenizer.json`, `metrics.csv`, `samples.txt`, `final_samples.txt` |
| Kaggle kernel | `uchitchakma/electron-train-25m` |

Sample (final model): *"Once upon a time, there was a little girl called Lucy. She was three
years old. One day, Lucy saw a very special box. Inside the box was a toy..."*

## Run 2 — Electron-100M "tiny DeepSeek" (in progress)

| | |
|---|---|
| Design | `docs/superpowers/specs/2026-12-17-tiny-deepseek-design.md` |
| Plan | `docs/superpowers/plans/2026-12-17-tiny-deepseek-100m.md` |
| Model | `configs/electron-100m.json` — 100.68M params, 12 layers, 768 width, 12 heads, 4 KV heads, 32,768 vocab, 1024 ctx |
| Data | 70% FineWeb-Edu, 15% Python-Edu, 10% TinyStories, 5% Cosmopedia-v2 |
| Schedule | 1B tokens first (15,259 steps × 65,536 tokens), then resume to 5B |
| Hardware | 1× Kaggle T4, fp16 + GradScaler, resumable across sessions |
| Status | planned / starting |

## Planned ladder

| Rung | Params | Why |
|---|---|---|
| 3 | ~300M | same recipe, more compute |
| 4 | ~1B | the realistic ceiling of free-compute from-scratch training |
| North star | 2B | capable agentic coding assistant; needs rented GPUs, tracked honestly |
