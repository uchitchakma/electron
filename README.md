# Electron ⚡

A language model built **from scratch**: tokenizer, transformer architecture, data pipeline and
training loop. No `transformers`, no `tokenizers`, no training framework — just PyTorch, NumPy
and code you can read top to bottom.

Electron is a learning/portfolio project that reproduces the *real* LLM pipeline used by
frontier labs — byte-level BPE → decoder transformer → large-scale next-token pretraining —
at a scale that runs on free Kaggle GPUs. The point is not to beat GPT; the point is that
every stage is visible, reproducible and explained here.

The repository ships **two models**:

| Track | Model | What it proves |
|---|---|---|
| **1 — from scratch** | `Electron-25M` (24.65M params, trained from random init) | Every component is ours: tokenizer, architecture, data pipeline, training loop. |
| **2 — fine-tune** | `Electron-Coder-1.7B` (Qwen3-1.7B + our LoRA SFT, exported to GGUF) | A genuinely useful, lightweight coding/agentic assistant that runs on a low-RAM laptop. |

Track 2 exists because "from scratch at 25M params" and "a model you would actually use" are
different goals. The honest way to get both is to build the small model end-to-end **and**
specialize a strong small open base with our own data, training and packaging.

---

## Table of contents

- [Status & results](#status--results)
- [The full pipeline](#the-full-pipeline)
- [1. Tokenizer — byte-level BPE from scratch](#1-tokenizer--byte-level-bpe-from-scratch)
- [2. Model — a Llama/DeepSeek-style transformer](#2-model--a-llamadeepseek-style-transformer)
- [3. Data — 564M tokens from TinyStories](#3-data--564m-tokens-from-tinystories)
- [4. Training — resumable pretraining on Kaggle T4s](#4-training--resumable-pretraining-on-kaggle-t4s)
- [5. Evaluation & sampling](#5-evaluation--sampling)
- [Track 2 — Electron-Coder-1.7B](#track-2--electron-coder-17b-fine-tune-of-an-open-base)
- [Repository structure](#repository-structure)
- [Running locally](#running-locally)
- [Running on Kaggle](#running-on-kaggle)
- [Low-RAM deployment (GGUF + Ollama)](#low-ram-deployment-gguf--ollama)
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

### Track 2 — Electron-Coder-1.7B (fine-tuned)

| | |
|---|---|
| Base model | Qwen3-1.7B (1.72B params, Apache-2.0) |
| Method | LoRA SFT, rank 16 / alpha 32 on q,k,v,o,gate,up,down projections (17.4M trainable, 1.01%) |
| Data | 13,165 conversations from 4 open sources (agentic coding, tool calling, code reasoning, general reasoning) |
| Format | ChatML (`<\|im_start\|>role … <\|im_end\|>`), assistant-only loss masking |
| Training | 1,584 steps × 16,384 tokens ≈ 26M tokens, fp16 + GradScaler, 1× T4 |
| Eval | Held-out val loss + sample generations every 100/200 steps |
| Export | merged fp16 → GGUF f16 → **GGUF Q4_K_M (~1.1 GB)**; plus an **uncensored** variant via refusal-direction ablation |
| Benchmark | 12-task Python mini-benchmark (`electron/eval_code.py`, pass@1) — *(filled from the run)* |

Both runs are reproducible from the notebooks in `kaggle/` (built by `scripts/build_kaggle.py`).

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

| Config | ~Params | Where it runs | Status |
|---|---|---|---|
| `configs/smoke-1m.json` | ~0.3M | CPU, seconds | Code/CI check |
| `configs/electron-25m.json` | 24.65M | Kaggle T4 ×2 | **Trained in this project** |
| `configs/electron-8b.json` | ~8B | Multi-GPU rental | Scaling target — see below |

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

## Track 2 — Electron-Coder-1.7B (fine-tune of an open base)

**Why this track exists.** A 25M-parameter model trained on TinyStories proves the pipeline, but
it cannot be a useful coding assistant. A 1.7B open base *can* — and specializing it ourselves
with curated data, our own training loop and our own packaging gives a model that is genuinely
ours in behavior, not just a download.

**Base:** [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0). Small enough to
run quantized on a laptop, strong enough to code.

### The data mix (`scripts/build_sft_data.py`)

| Source | Rows | What it teaches |
|---|---|---|
| `thoughtworks/agentic-coding-trajectories` | 3,000 | SWE-agent style repo work: inspect files, edit, run commands, read observations |
| `NousResearch/hermes-function-calling-v1` | 7,594 | Tool/function calling and JSON-mode agentic responses |
| `nvidia/OpenCodeReasoning-2` (Python shard) | 2,211 | Competitive-programming reasoning traces + solutions |
| `open-thoughts/OpenThoughts-114k` | 3,358 | General step-by-step reasoning |
| **Total** | **13,165** | 12,685 train / 391 val, avg ~3.9k chars per conversation |

Everything is normalized to `{"messages": [{"role": ..., "content": ...}]}` JSONL. Conversations
are truncated to a character budget, must contain at least one substantive assistant turn, and
must end on an assistant turn (dangling observations teach nothing).

### The fine-tuning method (`electron/sft.py`)

- **ChatML rendering** — `<|im_start|>role\ncontent<|im_end|>\n`, the format Qwen3 already knows.
- **Assistant-only loss** — prompt/system/observation tokens get label `-100`; the model is only
  trained on what it should say, not on the user's text or tool output.
- **LoRA** — rank 16, alpha 32, dropout 0.05 on all seven projection matrices. 17.43M trainable
  parameters out of 1.72B (1.01%), so the base weights stay frozen and the adapter is ~35 MB.
- **Precision** — fp16 + `GradScaler` (T4 has no native bf16), gradient checkpointing,
  `scaled_dot_product_attention`.
- **Schedule** — AdamW (0.9, 0.95), LR 1e-4 with 3% warmup then cosine decay to 10%,
  gradient clip 1.0, 2 epochs ≈ 1,584 steps × 16,384 tokens ≈ 26M tokens.
- **Outputs** — `adapter_final/`, `adapter_best/`, merged fp16 model, `metrics.csv`,
  `samples.txt`, `summary.json`.

No TRL, no `SFTTrainer`: the rendering, masking, batching, schedule and eval loop are all
explicit in one file.

### Uncensoring (refusal-direction ablation)

`electron/ablate.py` implements **abliteration** (Arditi et al., 2024): refusal behavior in
chat models is mediated by a low-dimensional direction in the residual stream. We:

1. Run the merged model on 100 AdvBench harmful prompts and 100 Alpaca harmless prompts,
   collecting last-token hidden states at every layer.
2. Compute a per-layer refusal direction `r_l = normalize(mean_harmful - mean_harmless)`.
3. Orthogonalise every weight that writes to the residual stream — attention `o_proj`, MLP
   `down_proj`, and the token embeddings / LM head — against `r_l`:
   `W ← W − r (rᵀ W)`.

It is a rank-1 weight edit per layer, no training. Refusal rate (heuristic keyword match on
40 held-out harmful prompts) is measured before and after and written to
`ablation_summary.json`. We also re-run the code benchmark to measure capability retention.

The Kaggle kernel `electron-coder-uncensored` loads Qwen3-1.7B + the SFT adapter, merges,
abliterates, and exports GGUF Q4_K_M. Caveat: ablation reduces refusals substantially but is
not a guarantee of "zero refusals", and stronger ablations can degrade reasoning/coding quality.

### Export to low-RAM (GGUF)

The Kaggle notebook converts the merged model with llama.cpp:

```
merged fp16 (~3.4 GB) → GGUF f16 (~3.4 GB) → GGUF Q4_K_M (~1.1 GB)
```

Q4_K_M is the sweet spot: ~4.5 bits per weight, near-fp16 quality at a third of the size. A
1.7B Q4_K_M model needs roughly **1.5–2 GB of RAM** at 4k context, so it runs comfortably on an
8 GB laptop (or even a phone with a smaller quant).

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
│   ├── sft.py           # LoRA SFT: ChatML, assistant-only loss, eval, samples, merge
│   ├── ablate.py        # refusal-direction ablation (abliteration), before/after eval
│   └── eval_code.py     # 12-task Python pass@1 benchmark (HF or GGUF backend)
├── configs/
│   ├── smoke-1m.json    # tiny config for CPU checks
│   ├── electron-25m.json# the trained from-scratch model
│   └── electron-8b.json # scaling target (not runnable on free compute)
├── scripts/
│   ├── build_kaggle.py    # packages code as a Kaggle dataset + generates both notebooks
│   └── build_sft_data.py  # downloads/normalizes the 4-source SFT mix
├── deploy/
│   └── Modelfile        # Ollama definition for Electron-Coder Q4_K_M
├── tests/
│   └── test_pipeline.py # CPU correctness checks
├── kaggle/              # generated: dataset zip, pretrain notebook, finetune notebook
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

Track 2 (fine-tuning) needs `transformers`, `peft`, `accelerate`, `datasets`:

```bash
uv pip install --python .venv/bin/python transformers peft accelerate datasets
python scripts/build_sft_data.py --out sft          # downloads + normalizes the 4 sources
PYTHONPATH=. .venv/bin/python -m electron.sft \
  --model Qwen/Qwen3-1.7B --train sft/train.jsonl --val sft/val.jsonl \
  --out runs/coder-sft --epochs 2 --max-seq-len 1024
```

## Running on Kaggle

Both tracks are packaged as notebooks by one script:

1. `python scripts/build_kaggle.py` — builds `kaggle/dataset/` (code), `kaggle/kernel/`
   (pretraining notebook) and `kaggle/finetune/` (SFT + GGUF notebook).
2. Create the dataset and push the kernels.

```bash
kaggle datasets create -p kaggle/dataset --dir-mode zip

# Track 1: pretrain Electron-25M from scratch
kaggle kernels push -p kaggle/kernel --accelerator NvidiaTeslaT4
kaggle kernels status uchitchakma/electron-train-25m
kaggle kernels output uchitchakma/electron-train-25m -p kaggle_output

# Track 2: fine-tune + export Electron-Coder-1.7B
kaggle kernels push -p kaggle/finetune --accelerator NvidiaTeslaT4
kaggle kernels status uchitchakma/electron-coder-sft-1-7b
kaggle kernels output uchitchakma/electron-coder-sft-1-7b -p kaggle_coder_output
```

The pretraining notebook: downloads TinyStories → trains the BPE tokenizer on a 40 MB sample →
tokenizes the full corpus in parallel → runs `electron.train --max-hours 9` → prints samples.
`PYTHONUNBUFFERED=1` is set so logs stream live.

The fine-tune notebook: installs `transformers`/`peft`/`datasets` → builds the 4-source SFT mix →
runs `electron.sft` (LoRA, 2 epochs) → prints validation/samples → converts and quantizes to
GGUF Q4_K_M. GPU and internet require a phone-verified Kaggle account.

---

## Low-RAM deployment (GGUF + Ollama)

After downloading `electron-coder-1.7b-Q4_K_M.gguf` (~1.1 GB) from the Kaggle output:

```bash
# Option A — Ollama (uses deploy/Modelfile for the exact ChatML template)
cd deploy
ollama create electron-coder -f Modelfile
ollama run electron-coder "Write a Python function that merges two sorted lists."

# Option B — llama.cpp directly
llama-cli -m electron-coder-1.7b-Q4_K_M.gguf -p "<|im_start|>user
Write a Python function that merges two sorted lists.<|im_end|>
<|im_start|>assistant
" -n 300
```

RAM: ~1.5–2 GB at 4k context (Q4_K_M). That is the "lightweight, runs on low RAM" target —
a 1.7B model that codes, calls tools, and fits on an 8 GB laptop.

### Use it from OpenCode (OpenAI-compatible API)

`deploy/serve.py` exposes the GGUF as an OpenAI-style endpoint, so it plugs into OpenCode or
any other OpenAI client:

```bash
pip install llama-cpp-python fastapi uvicorn
python deploy/serve.py --model deploy/electron-coder-1.7b-Q4_K_M.gguf --port 8000
```

Then configure a provider with base URL `http://localhost:8000/v1` and model
`electron-coder-1.7b`. Streaming and non-streaming completions are both supported.

Run the mini benchmark against either backend:

```bash
# merged fp16 (GPU/CPU via transformers)
python -m electron.eval_code --backend hf --model runs/coder-sft/merged

# quantized GGUF (llama-cpp-python)
python -m electron.eval_code --backend llama --model deploy/electron-coder-1.7b-Q4_K_M.gguf
```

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
pretending a fine-tuned base is "from scratch". Track 2 is explicitly labelled as a fine-tune —
the from-scratch model is Track 1, and neither claim borrows credibility from the other.

---

## Roadmap

1. **Finish the 25M run**: capture final val loss/perplexity, samples, loss curve in this README.
2. **Finish Electron-Coder-1.7B SFT**: capture val loss, sample generations, pass@1 on the
   12-task benchmark, and GGUF Q4_K_M size; publish release artifact.
3. **Improve the SFT mix**: more agentic trajectories (longer tool loops), verified code
   solutions, and a preference/DPO pass on failed code attempts.
4. **Scale the from-scratch model**: 125M → 350M (config change; bigger Kaggle/Lightning/rented GPU runs).
5. **Code data for pretraining**: add Python/StarCoder subsets for multi-domain pretraining.
6. **Architecture experiments**: GQA vs MHA, RoPE theta, context extension to 2048+, data dedup.
7. **Serve it as an OpenCode provider**: wrap the GGUF in an OpenAI-compatible endpoint so
   Electron-Coder can be used directly inside this agent harness.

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
