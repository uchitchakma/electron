<p align="left">
  <img src="assets/electron-logo.svg" alt="Electron AI" width="64" />
</p>

# Electron

A language model built **from scratch**: tokenizer, transformer architecture, data pipeline and
training loop. No `transformers`, no `tokenizers`, no training framework — just PyTorch, NumPy
and code you can read top to bottom.

Electron is a learning/portfolio project that reproduces the *real* LLM pipeline used by
frontier labs — byte-level BPE → decoder transformer → large-scale next-token pretraining —
at a scale that runs on free Kaggle GPUs. The point is not to beat GPT; the point is that
every stage is visible, reproducible and explained here.

The repository ships **one model family, built from scratch**:

| Model | Status | What it proves / achieves |
|---|---|---|
| `Electron-25M` (24.65M params, random init) | ✅ Complete | TinyStories v2 (`458.8M` tok) — **val_loss `1.1526` (`ppl 3.17`)** |
| `Electron-100M` (100.68M params, random init) | ✅ Complete | 32k vocab, GQA, 2×T4 DDP (`1.77×`), `1.71B` tok — **val_loss `2.8865` (`bpb 0.9171`)** |
| `Electron-300M` (304.14M params, random init) | ✅ Live (`SFT v21`) · `overtrain-v5` (`+1B → 5.36B`) running | **`~4.36B` base tokens** (`overtrain-v4` val **`1.3510` / `ppl 3.86`**), **`SFT v21` (`~32/41` expanded eval + `~14/15` Hindi = `~46/56`, `10/12` abstention)** |

- **Live Playground (UCDREAMS Server):** https://ucdreams.com/electron-ai/playground/
- **Full Story & Documentation:** https://ucdreams.com/electron-ai/
- **Desktop Agent Harness (Rust + Tauri 2 + React):** https://github.com/uchitchakma/Electron-AI-Harness ([Docs Page](https://ucdreams.com/electron-ai/harness/))
- **Download `Q8_0` GGUF (`309 MB`, runs offline in `llama.cpp` / Electron AI Harness):** https://ucdreams.com/electron-ai/harness/

### Quick local run (`Q8_0` GGUF, ~170 tok/s on Apple Silicon)

```bash
llama-completion -m electron-ai-300m.gguf --no-conversation \
  -p "<|user|>write a python function to check if a number is prime<|end|><|assistant|>" \
  -r "<|end|>" -r "<|user|>" -n 256 --temp 0.25 -c 2048
```

No fine-tuning of other people's models: every weight here starts from random initialization and
is trained by the code in this repository. The 100M run is documented in
`docs/superpowers/specs/2026-12-17-tiny-deepseek-design.md`.

---

## Table of contents

- [Status & results](#status--results)
- [The full pipeline](#the-full-pipeline)
- [1. Tokenizer — byte-level BPE from scratch](#1-tokenizer--byte-level-bpe-from-scratch)
- [2. Model — a Llama/DeepSeek-style transformer](#2-model--a-llamadeepseek-style-transformer)
- [3. Data — 564M tokens from TinyStories](#3-data--564m-tokens-from-tinystories)
- [4. Training — resumable pretraining on Kaggle T4s](#4-training--resumable-pretraining-on-kaggle-t4s)
- [5. Evaluation & sampling](#5-evaluation--sampling)
- [Training log](#training-log)
- [Repository structure](#repository-structure)
- [Running locally](#running-locally)
- [Running on Kaggle](#running-on-kaggle)
- [Why not 8B from scratch on Kaggle?](#why-not-8b-from-scratch-on-kaggle)
- [Design decisions & trade-offs](#design-decisions--trade-offs)
- [Roadmap](#roadmap)
- [References](#references)

---

## Status & results

### Track 1 — Electron-25M (from scratch)

| | |
|---|---|
| Model class | Decoder-only transformer, 24.65M parameters (Llama/DeepSeek-style) |
| Tokenizer | Byte-level BPE, 4,096 vocab (3,837 learned merges + 256 bytes + 3 special tokens) |
| Corpus | TinyStories v2 (GPT-4 cleaned): 564.4M train tokens, 5.7M val tokens |
| Compute | Kaggle GPU: 2× Tesla T4 (T4 x2 accelerator), single GPU used for training |
| Training | 14,000 steps × 32,768 tokens/step ≈ 459M tokens |
| Precision | fp16 mixed precision + GradScaler (T4 has no native bf16) |
| Optimizer | AdamW (β=0.9, 0.95), weight decay 0.1, cosine LR with warmup |
| Throughput | ~49k tokens/s on one T4 (~2.5 h for 459M tokens) |
| Checkpoint @ 1,000 steps | val_loss **1.647** / perplexity **5.19** |
| Final metrics | 14,000/14,000 steps · 458.8M tokens · **best val_loss 1.1526** (perplexity **3.17**) |
| Sample output | See [Sample generations](#sample-generations) |

The run is resumable: `latest.pt`, `best.pt`, `final.pt`, `metrics.csv` and `samples.txt` are
saved by the training script in the run directory on Kaggle.

### Electron-100M (complete)

Scaled to `100.68M` parameters (`12` layers, `d_model 768`, `12/4` GQA), the **`32,768` byte-level BPE tokenizer** (`32,509` merges), and `2× Tesla T4` DDP (`1.77×` real throughput scaling), reaching **`1.71B` tokens** (`val_loss 2.8865`, `bpb 0.9171`). Design and plan live in `docs/superpowers/`.

### Flagship — Electron-300M (`304.14M` params, live + active max-out)

| | |
|---|---|
| Model class | Decoder-only transformer, **`304.14M` parameters** (`270.58M` non-embedding), pure `torch.nn` |
| Architecture | `24` layers · `d_model = 1024` · `d_ff = 2816` (SwiGLU) · `16` Q heads / `4` KV heads (4:1 GQA, `head_dim = 64`) · RoPE (`θ = 10,000`) · pre-norm `fp32` RMSNorm (`ε = 1e-6`) · tied embeddings · `max_seq_len = 2048` |
| Tokenizer | Custom byte-level BPE (`electron/tokenizer.py`), **`32,768` vocab** (`256` bytes + `32,509` merges + `<\|end\|>`, `<\|user\|>`, `<\|assistant\|>`), zero `<unk>` |
| Pretraining (`~4.36B` tok complete) | `~3.36B` general+code+math (`FineWeb-Edu`, `CodeParrot-Clean`, `Cosmopedia-v2`, `TinyStories`, `OpenWebMath`, `FineMath-4+`) + **`1.00B` `overtrain-v4`** (`55%` Python + `25%` math + `20%` edu; **best val `1.3510` / `ppl 3.86`**) |
| Active continuation (`overtrain-v5`) | **`+1.00B` focused multi-language Code/Web/DevOps** at full `seq_len = 2048` (`OpenCoder` web-code `29.1%`, `StackExchange` `20.1%`, `CodeParrot` `20.1%`, non-minified `the-stack-smol-xl` `JS/HTML/CSS/TS/PHP/Shell/SQL/Dockerfile` `12.5%`, `FineWeb-Edu` `10.1%`, `Cosmopedia-v2` `8.1%`) |
| Live SFT (`SFT v21`) | Fresh 750-step consolidated fine-tune from `overtrain-v4` on `64,992` examples (`8.65M` tokens, assistant-only loss mask): **`~32/41` expanded eval + `~14/15` Hindi (`~46/56`)**, `10/12` abstention |
| Compute & precision | Early `0 → 2.46B`: `2× Tesla T4` DDP (`nccl`, `fp16` + `GradScaler`); `2.46B → 5.36B+` & SFT: **`1× NVIDIA L4 (23 GB)`** (`bf16` autocast, fused AdamW `β=(0.9, 0.95)`, `65,536` tok/step, `~10.1k–11.0k tok/s`) |
| Deployment | `fp16` server weights (`645 MB`) on UCDREAMS Server + **`Q8_0` GGUF (`309 MB`)** bundled inside **Electron AI Harness** (Rust `harness-core` + Tauri 2 desktop agent runtime) |

---

## The full pipeline

```
TinyStories v2 (~2.2 GB text)
        │
        ▼
[1] Tokenizer training  ──  40 MB sample → 3,837 BPE merges → vocab 4,096   (6.2 s)
        │
        ▼
[2] Tokenize corpus      ──  2.2 GB text → uint16 token shards              (150 s, 3.76M tok/s)
        │                   train.bin = 564,437,136 tokens
        │                   val.bin   =   5,699,218 tokens
        ▼
[3] Pretraining          ──  24.65M-param transformer, next-token prediction
        │                   AdamW + warmup + cosine LR + grad clip + fp16 AMP
        │                   eval every 500 steps, samples every 1,000 steps
        ▼
[4] Outputs              ──  latest.pt / best.pt / final.pt, metrics.csv, samples.txt
        │
        ▼
[5] Inference            ──  generate.py: top-k/top-p sampling with KV cache
```

---

## 1. Tokenizer — byte-level BPE from scratch

**File:** `electron/tokenizer.py`

A byte-level Byte-Pair-Encoding tokenizer, the same algorithm family behind GPT-2/3/4, Llama
and DeepSeek. It is trained in pure Python, with no `tokenizers` library.

**How it works**

1. Every UTF-8 byte is a base token (`0–255`). Nothing is ever "unknown" — any byte sequence
   decodes back to text.
2. Text is pre-tokenized with a GPT-2-style regex so merges never cross word boundaries:
   contractions, words (with optional leading space), numbers, punctuation, whitespace runs.
3. Unique words are counted. Each unique word becomes a tuple of byte ids; its frequency
   weights its contribution to pair counts.
4. Repeat `vocab_size - 256 - specials` times: take the most frequent adjacent pair, merge it
   into a new token id `256 + i`. An inverted index (`pair → word ids`) updates only the words
   containing that pair, and a lazy max-heap finds the best pair — this is what makes pure
   Python fast enough to train 3,837 merges in seconds.
5. Encoding reuses the merges ordered by rank (lowest rank first) with a **per-word cache**,
   since real text repeats words constantly.

**Special tokens:** `<|end|>`, `<|user|>`, `<|assistant|>` are reserved at the top of the
vocabulary for the future instruction-tuning stage and are matched before BPE.

**Measured performance (TinyStories):**

| Metric | Value |
|---|---|
| Vocab size | 4,096 |
| Learned merges | 3,837 |
| Training time (40 MB sample) | 6.2 s |
| Compression | ~3.96 characters per token |
| Encode speed (macOS M2 slice) | ~17 MB/s (≈4.3M tok/s) |
| Corpus tokenization (Kaggle, 4 workers) | 2.2 GB → 564.4M tokens in 150 s (3.76M tok/s) |

**Persistence:** `tokenizer.save(path)` writes a small JSON with merges + special tokens;
`BPETokenizer.load(path)` restores it exactly. `encode(decode(ids))` is lossless.

---

## 2. Model — a Llama/DeepSeek-style transformer

**File:** `electron/model.py`

A modern decoder-only transformer written in plain `torch.nn`. It uses the same building
blocks as Llama / DeepSeek base models (in a compact, readable form).

### Architecture

```
token ids (B, T)
   │
   ▼
Embedding (vocab 4096 → d_model 512), tied with lm_head
   │
   ├─× 8 blocks ──────────────────────────────────────────────┐
   │   x = x + Attention(RMSNorm(x))        ← RoPE + GQA       │
   │   x = x + SwiGLU_MLP(RMSNorm(x))                          │
   └────────────────────────────────────────────────────────────┘
   │
   ▼
RMSNorm → Linear (d_model → vocab) → logits (next-token distribution)
```

**Components**

- **RMSNorm** — normalizes by root-mean-square (no mean subtraction, no bias):
  `x / sqrt(mean(x²) + ε) * γ`. Applied before attention and MLP (pre-norm), plus a final norm.
- **RoPE (rotary position embeddings)** — positions are injected by rotating pairs of Q/K
  channels by an angle proportional to position; no learned position parameters. Precomputed
  cos/sin table covers `max_seq_len`.
- **Grouped-Query Attention (GQA)** — 8 query heads share 2 KV heads, cutting KV memory and
  compute for inference while keeping expressivity. Uses PyTorch's fused
  `F.scaled_dot_product_attention` (FlashAttention-style kernel on CUDA).
- **KV cache** — generation feeds one new token at a time and reuses past keys/values, so
  each decoding step costs O(1) new work instead of re-encoding the whole prefix. The cache
  is checked against a full forward pass for numerical consistency in the tests.
- **SwiGLU MLP** — gated feed-forward: `down(silu(gate(x)) * up(x))`, `d_ff = 1408`.
- **Weight tying** — input embedding matrix and output `lm_head` share parameters (saves
  ~2.1M parameters). Residual-path output projections are scaled by `1/√(2·n_layers)`
  (GPT-2 style) for stable deep-net initialization; other weights ~ N(0, 0.02).

### The 25M configuration (`configs/electron-25m.json`)

| Hyperparameter | Value |
|---|---|
| vocab_size | 4,096 |
| d_model | 512 |
| n_layers | 8 |
| n_heads / n_kv_heads | 8 / 2 (GQA) |
| head_dim | 64 |
| d_ff (SwiGLU) | 1,408 |
| max_seq_len | 512 |
| rope_theta | 10,000 |
| tie_embeddings | true |
| **Total parameters** | **24.65M** (incl. 2.10M tied embeddings) |

### Configurations in the repo

| Config | ~Params | Architecture (`L / d / H / KV / ctx / vocab`) | Status |
|---|---|---|---|
| `configs/smoke-1m.json` | ~0.3M | Tiny CPU sanity check | Code/CI check |
| `configs/electron-25m.json` | `24.65M` | `8 / 512 / 8 / 2 / 512 / 4,096` | ✅ Complete (`458.8M` tok, `val 1.1526`) |
| `configs/electron-100m.json` | `100.68M` | `12 / 768 / 12 / 4 / 1024 / 32,768` | ✅ Complete (`1.71B` tok, `2×T4` DDP) |
| `configs/electron-300m.json` | **`304.14M`** | **`24 / 1024 / 16 / 4 / 2048 / 32,768`** | ✅ **Flagship (`4.36B` base + `SFT v21` live; `overtrain-v5` `+1B` running)** |
| `configs/electron-8b.json` | ~8B | `32 / 4096 / 32 / 8 / 8192 / 128,256` | Scaling target — see below |

`configs/electron-8b.json` is a Llama-8B-shaped config (`d_model 4096, 32 layers, 32 heads,
8 KV heads, d_ff 14336, vocab 128256, ctx 8192`) kept as the scaling endpoint. The same
model code runs it unchanged; only compute is missing.

---

## 3. Data — 564M tokens from TinyStories

**File:** `electron/data.py`

**Dataset:** [TinyStories v2 (GPT-4 cleaned)](https://huggingface.co/datasets/roneneldan/TinyStories)
— short stories using simple English. It is the standard small-scale corpus for language
model research because even tiny models learn coherent, grammatical text on it, which makes
loss curves and samples easy to interpret. Train file 2.23 GB, validation 22.5 MB.

**Pipeline**

1. Download train/val text (streaming, progress-logged).
2. Parallel tokenization with `multiprocessing.Pool`: the file is cut into chunks at newline
   boundaries, each worker encodes its chunk with its own tokenizer instance, the parent
   writes results **in order**.
3. Output is a flat `uint16` binary file (one 2-byte token per id; vocab < 65,536). This is
   memory-mapped with `np.memmap` for training, so the dataset can exceed RAM and random
   windows are essentially free.
4. `TokenDataset.get_batch` samples random contiguous windows: inputs `x = tokens[s : s+T]`,
   targets `y = tokens[s+1 : s+1+T]` (next-token prediction).

| Split | Size | Tokens | Compression |
|---|---|---|---|
| Train | 2,227.8 MB | 564,437,136 | ~3.95 chars/token |
| Validation | 22.5 MB | 5,699,218 | ~3.95 chars/token |

At 459M training tokens and 24.65M parameters, Electron sees **~18.6 tokens per parameter** —
right around the Chinchilla-optimal ~20 tokens/param ratio.

---

## 4. Training — resumable pretraining on Kaggle T4s

**File:** `electron/train.py`

The loop is built for **interruptible free compute**: Kaggle notebooks end sessions, quotas
reset, GPUs get preempted. Every 500 steps a checkpoint saves model + optimizer state + step
+ tokens seen + best val loss, and `--resume` continues exactly where it left off (including
learning-rate schedule).

**Objective:** standard next-token prediction with cross-entropy loss over all positions.

**Optimization:**

| Setting | Value |
|---|---|
| Optimizer | AdamW, β = (0.9, 0.95), eps = 1e-8 |
| Weight decay | 0.1 on 2-D weights only (no decay on norms/embeddings) |
| Learning rate | 6e-4 peak, 200-step linear warmup, cosine decay to 10% of peak |
| Gradient clipping | global norm 1.0 |
| Batch size | 32 sequences × 512 tokens × 2 grad-accum = **32,768 tokens/step** |
| Steps | 14,000 → **459M tokens** (~0.81 epoch of train.bin) |
| Precision | fp16 autocast + `GradScaler` on T4 (no bf16 on Turing); fp32 on CPU/MPS |
| Eval | 20 batches of validation loss/perplexity every 500 steps |
| Samples | 2 prompts × 100 tokens every 1,000 steps (`temperature 0.8, top-k 50, top-p 0.95`) |
| Checkpoints | every 500 steps: `latest.pt`, plus `best.pt`, final `final.pt` |

**Kaggle environment facts from the run:** 2× Tesla T4 (15.6 GB each), CUDA `torch 2.11.0+cu130`,
GPU 0 used for training; ~12 h max session; `--max-hours 9` stops gracefully and saves.

**Logged artifacts:** `metrics.csv` (step, tokens, loss, val_loss, lr, tok/s), `samples.txt`
(rolling generations), `final_samples.txt`, checkpoints.

---

## 5. Evaluation & sampling

- **Validation loss / perplexity** — cross-entropy on 20 fixed validation batches
  (batch 32, seq 512) evaluated every 500 steps. Perplexity = exp(val_loss). A vocab of 4,096
  means random guessing = ln(4096) ≈ 8.32 loss (perplexity 4,096); a healthy small model on
  TinyStories lands far below that.
- **Sample generations** — greedy is not used; sampled with temperature 0.8, top-k 50,
  top-p 0.95. Samples are written every 1,000 steps so progress is visible: early samples are
  word salad, later ones become grammatical stories.
- **Functional checks** — `tests/test_pipeline.py` verifies tokenizer round-trip (including
  Unicode and special tokens), cached vs. full-forward equivalence, that an optimizer step
  reduces loss, and exact parameter counts.

### Sample generations

Final model (`best.pt`, step 14,000, val_loss 1.1526), temperature 0.8 / top-k 50 / top-p 0.95:

> **Once upon a time,** there was a little girl called Lucy. She was three years old.
> One day, Lucy saw a very special box. Inside the box was a toy. Lucy was so excited to
> have the toy. Lucy's mom said: "Would you like to share the toy?" Lucy smiled and said:
> "Yes, please!" So Lucy and her mom took the toy and both of them felt so happy and they
> hugged each other tight.

> **Tom was very sad because** he could not play with his friends. He walked back to his
> house. Tom's mom saw him and asked, "What happened, Tom?" Tom told his mom about the
> broken toy. His mom said, "We need to replace the toy." Tom was sad, but he understood.
> The next day, Tom's friend, Sam, came to play. They played with the toy and had lots of
> fun. Tom was happy that his mom replaced the broken toy.

The progression is in `samples.txt` (every 1,000 steps): at step 1,000 (val 1.647) the
stories already have grammar but drift in topic; by the final steps they stay coherent
across a full paragraph.

### Try it in the browser (`electron/serve_tiny.py`)

A zero-dependency local web UI + JSON API for the 25M model (stdlib `http.server` + the repo's
own torch code, no Gradio/npm):

```bash
.venv/bin/python -m electron.serve_tiny \
  --ckpt runs/electron-25m/final.pt --tokenizer runs/electron-25m/tokenizer.json
# open http://127.0.0.1:7860
```

The page has a prompt box (with starter chips), sliders for new tokens / temperature / top-k /
top-p and a seed, and streams back the continuation with tok/s. API endpoints:
`GET /api/info`, `POST /api/generate` (JSON: `prompt`, `max_new_tokens`, `temperature`,
`top_k`, `top_p`, `seed`). It is localhost-only by default and needs no internet.

---

## Training log

All runs in order, with configs and results (details in [`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md)):

| # | Model | Data | Tokens | Result | Status |
|---|---|---|---|---|---|
| 1 | Electron-25M (24.65M) | TinyStories v2 | 458.8M | val_loss `1.1526` · ppl `3.17` | ✅ done |
| 2 | Electron-100M (100.68M) | FineWeb-Edu + Stories + Cosmopedia | 1.71B | val_loss `2.8865` · bpb `0.9171` (2×T4 DDP) | ✅ done |
| 3 | Electron-300M base (`data300m`) | 55% FineWeb-Edu, 20% Python, 10% math, 15% stories/cosmopedia | ~3.36B | val_loss `2.5582` · bpb `0.8902` | ✅ done |
| 4 | Electron-300M `overtrain-v4` | 55% CodeParrot, 25% FineMath/OpenWebMath, 20% edu | +1.00B (**~4.36B** total) | **val_loss `1.3510` · ppl `3.86`** (`15,260` steps, L4 `bf16`) | ✅ done |
| 5 | Electron-300M `SFT v1–v20` | Iterative chat, code, Hindi/Hinglish, masked loss & filter audits | 5M–44M / run | Progressed `4.0/41` (`v12`) → `26.0/41 + 10.5/15` (`v18`) | ✅ logged |
| 6 | **Electron-300M `SFT v21`** | Fresh consolidated SFT (`64,992` examples, `8.65M` tok) from `overtrain-v4` | 8.65M (`750` steps) | **`~32/41` expanded + `~14/15` Hindi (`~46/56`)**, `10/12` abstention | ✅ **live & GGUF** |
| 7 | Electron-300M `overtrain-v5` + `SFT v22` | Multi-lang Web/JS/HTML/CSS/Shell/StackExchange/OpenCoder (`seq 2048`) + 1:1 Harness `<tool>` trajectories | +1.00B (**→ 5.36B**, toward `10B`) | L4 `bf16` training + E2E Harness benchmark gate | 🚧 running |

---

## Repository structure

```
electron/
├── electron/
│   ├── __init__.py      # package exports
│   ├── tokenizer.py     # byte-level BPE from scratch (train / encode / decode / save / load)
│   ├── model.py         # RMSNorm, RoPE, GQA attention, SwiGLU, Electron transformer, generate()
│   ├── data.py          # download, parallel tokenize to uint16, TokenDataset
│   ├── train.py         # resumable pretraining loop + eval + sampling + checkpoints
│   ├── generate.py      # load checkpoint, sample with top-k/top-p + KV cache
│   ├── serve_tiny.py    # local web UI + JSON API for Electron-25M (http://127.0.0.1:7860)
│   └── eval_code.py     # 12-task Python benchmark for any Electron checkpoint
├── configs/
│   ├── smoke-1m.json                  # tiny config for CPU checks
│   ├── electron-25m.json              # 24.65M TinyStories model
│   ├── electron-100m.json             # 100.68M 32k-vocab DDP model
│   ├── electron-300m.json             # 304.14M flagship architecture (24L, 16/4 GQA, ctx 2048)
│   ├── electron-300m-overtrain-v5.json# focused +1B code/web/devops 2048-ctx continuation
│   ├── electron-300m-sft-v21.json     # live SFT v21 config
│   ├── electron-300m-sft-v22.json     # Harness-matched agentic SFT v22 config
│   └── electron-8b.json               # 8B scaling reference config
├── scripts/
│   ├── build_corpus.py                # streams public HF datasets -> 32k tokenizer -> uint16 corpus
│   ├── build_overtrain_v5.py          # 13-source multi-language code/web/devops 1B builder
│   ├── build_sft_v21.py               # consolidated SFT v21 dataset builder (65k examples)
│   ├── build_sft_agent_v22.py         # execution-verified 1:1 Harness <tool> + skill SFT builder
│   ├── eval_harness_e2e.py            # sandboxed end-to-end tool/coding/server/skill benchmark
│   ├── export_hf_llama.py             # exports Electron .pt -> HF LlamaForCausalLM safetensors
│   └── build_kaggle.py                # packages code & checkpoints for Kaggle
├── tests/
│   ├── test_pipeline.py # CPU correctness checks
│   └── test_build_corpus.py
├── docs/superpowers/    # design docs and plans
├── kaggle/              # generated: dataset zip and training notebooks
├── README.md
└── .gitignore
```

---

## Running locally

```bash
cd electron
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch numpy tqdm kaggle

# correctness checks (CPU, a few seconds)
PYTHONPATH=. .venv/bin/python tests/test_pipeline.py

# quick CPU demo (train a tiny model on text, e.g. after preparing data/)
PYTHONPATH=. .venv/bin/python -m electron.train --config configs/smoke-1m.json --out runs/smoke

# sample from any checkpoint
PYTHONPATH=. .venv/bin/python -m electron.generate \
  --ckpt runs/smoke/final.pt --tokenizer data/tokenizer.json \
  --prompt "Once upon a time," --max-new-tokens 120
```

To prepare data locally (any text corpus works):

```python
from electron import BPETokenizer
from electron.data import tokenize_file
tok = BPETokenizer().train(text, vocab_size=4096).save("data/tokenizer.json")
tokenize_file("corpus.txt", tok, "data/train.bin", workers=4)
```

## Running on Kaggle

Training is packaged as a notebook by one script:

1. `python scripts/build_kaggle.py` — builds `kaggle/dataset/` (code) and `kaggle/kernel/`
   (pretraining notebook).
2. Create the dataset and push the kernel.

```bash
kaggle datasets create -p kaggle/dataset --dir-mode zip

# pretrain Electron-25M from scratch
kaggle kernels push -p kaggle/kernel --accelerator NvidiaTeslaT4
kaggle kernels status uchitchakma/electron-train-25m
kaggle kernels output uchitchakma/electron-train-25m -p kaggle_output
```

The pretraining notebook: downloads TinyStories → trains the BPE tokenizer on a 40 MB sample →
tokenizes the full corpus in parallel → runs `electron.train --max-hours 9` → prints samples.
`PYTHONUNBUFFERED=1` is set so logs stream live. GPU and internet require a phone-verified
Kaggle account.

---

## Why not 8B from scratch on Kaggle?

The original goal was an 8B model. The arithmetic says that is not a free-compute project:

- **Chinchilla-optimal tokens:** ~20 × params → 160B tokens for 8B.
- **FLOPs:** `6 × N × D = 6 × 8e9 × 160e9 ≈ 7.7e21`.
  At a realistic ~30 TFLOPS from two T4s that is **~71,000 wall-hours ≈ 8 years continuous**
  — before Kaggle's ~30 h/week GPU quota (which stretches it to decades).
- **Memory:** bf16 weights (16 GB) + bf16 grads (16 GB) + AdamW fp32 moments (64 GB) + fp32
  master weights (32 GB) ≈ **128 GB** before activations; Kaggle gives 16 GB per T4.
- **Data:** free giant corpora (FineWeb 15T tokens, The Pile 800 GB) do not fit Kaggle's
  disk/session limits either.
- **Reference point:** DeepSeek-V3 (their paper, arXiv:2412.19437) is a 671B-parameter MoE
  pretrained on 14.8T tokens for **2.788M H800 GPU-hours**.

So Electron does the honest version: build and fully train a real model end-to-end on the
compute available, with a pipeline that scales unchanged (just bigger config and more GPUs).

---

## Design decisions & trade-offs

| Decision | Why |
|---|---|
| From-scratch tokenizer | The tokenizer is a core part of "owning" a model; BPE is small enough to implement in ~250 lines and teaches why compression matters for context and speed. |
| Byte-level (not word/char) | No unknown tokens; UTF-8 round-trips exactly; matches modern LLMs. |
| Llama-style dense transformer (RMSNorm, RoPE, SwiGLU, GQA) | Same proven recipe as open models; unlike DeepSeek's MoE it needs no expert routing to be correct, so 25M params train stably with the same code that scales to 8B. |
| Tied embeddings | Fewer parameters at small vocab; saves ~2.1M params out of 24.65M. |
| TinyStories | Small models can actually master it; loss and samples are interpretable rather than looking like random noise. |
| fp16 + GradScaler on T4 | Turing T4 lacks bf16; fp16 is ~2× faster than fp32 with the same memory. |
| Resumable checkpoints | Free Kaggle sessions are limited to ~12 h; losing a run on timeout is unacceptable. |
| Validation every 500 / samples every 1,000 | Cheap enough to run constantly, dense enough to see overfitting or divergence early. |

**Anti-goals:** claiming 8B-scale results without the compute; hiding behind a library call;
pretending a model trained on top of someone else's weights is "from scratch".

---

## Roadmap

1. ~~**Finish the 25M run**~~ ✅ done: 14,000 steps, val_loss `1.1526`, samples in this README.
2. ~~**Build the 100M "tiny DeepSeek" run**~~ ✅ done: 32k tokenizer, 2×T4 DDP (`1.77×`), `1.71B` tokens (taught us strict corpus share verification).
3. ~~**Electron-300M `~4.36B` base + `SFT v21` + `Q8_0` GGUF**~~ ✅ done: `overtrain-v4` (`val 1.3510`), `SFT v21` (`~46/56` combined eval, `10/12` abstention), live on UCDREAMS Server & bundled as **`Q8_0` GGUF (`309 MB`)** inside **Electron AI Harness**.
4. **Electron-300M Max-Out (`4.36B → 10B`) + Harness Co-Design** 🚧 running: `overtrain-v5` (`+1.00B` multi-language Web/JS/HTML/CSS/Shell/DevOps/StackExchange at `seq 2048`), Rust `harness-core` 2048-context exoskeleton + auto syntax verification, and execution-verified Agentic `SFT v22`.
5. **Scale to 500M / 1B+**: once the `300M` + Harness agentic recipe is maxed out and verified on real E2E tasks, scale the proven pipeline to the next rung.

---

## References

- DeepSeek-AI, *DeepSeek-V3 Technical Report*, arXiv:2412.19437 — MLA/MoE, 671B, 14.8T tokens, 2.788M H800 GPU-hours.
- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022 — ~20 tokens/param scaling rule.
- Touvron et al., *Llama 2* (RMSNorm, SwiGLU, RoPE); Ainslie et al., *GQA* (grouped-query attention).
- Eldan & Li, *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*, 2023.
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2) — BPE pre-tokenization pattern.
- Karpathy, `nanoGPT` / `minbpe` — inspiration for readable from-scratch training and BPE.

## License

MIT (see `LICENSE`).
