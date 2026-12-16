# Electron ⚡

A language model built **from scratch**: tokenizer, transformer architecture, data pipeline and
training loop. No `transformers`, no `tokenizers`, no training framework — just PyTorch, NumPy
and code you can read top to bottom.

Electron is a learning/portfolio project that reproduces the *real* LLM pipeline used by
frontier labs — byte-level BPE → decoder transformer → large-scale next-token pretraining —
at a scale that runs on free Kaggle GPUs. The point is not to beat GPT; the point is that
every stage is visible, reproducible and explained here.

---

## Table of contents

- [Status & results](#status--results)
- [The full pipeline](#the-full-pipeline)
- [1. Tokenizer — byte-level BPE from scratch](#1-tokenizer--byte-level-bpe-from-scratch)
- [2. Model — a Llama/DeepSeek-style transformer](#2-model--a-llamadeepseek-style-transformer)
- [3. Data — 564M tokens from TinyStories](#3-data--564m-tokens-from-tinystories)
- [4. Training — resumable pretraining on Kaggle T4s](#4-training--resumable-pretraining-on-kaggle-t4s)
- [5. Evaluation & sampling](#5-evaluation--sampling)
- [Repository structure](#repository-structure)
- [Running locally](#running-locally)
- [Running on Kaggle](#running-on-kaggle)
- [Why not 8B from scratch on Kaggle?](#why-not-8b-from-scratch-on-kaggle)
- [Design decisions & trade-offs](#design-decisions--trade-offs)
- [Roadmap](#roadmap)
- [References](#references)

---

## Status & results

| | |
|---|---|
| Model class | Decoder-only transformer, 24.65M parameters (Llama/DeepSeek-style) |
| Tokenizer | Byte-level BPE, 4,096 vocab (3,837 learned merges + 256 bytes + 3 special tokens) |
| Corpus | TinyStories v2 (GPT-4 cleaned): 564.4M train tokens, 5.7M val tokens |
| Compute | Kaggle GPU: 2× Tesla T4 (T4 x2 accelerator), single GPU used for training |
| Training | 14,000 steps × 32,768 tokens/step ≈ 459M tokens |
| Precision | fp16 mixed precision + GradScaler (T4 has no bf16) |
| Optimizer | AdamW (β=0.9, 0.95), weight decay 0.1, cosine LR with warmup |
| Throughput | *(filled from the run — see `metrics.csv` / `samples.txt`)* |
| Final metrics | Val loss / perplexity: *(filled from the run)* |
| Sample output | See [Sample generations](#sample-generations) |

The run is resumable: `latest.pt`, `best.pt`, `final.pt`, `metrics.csv` and `samples.txt` are
saved by the training script in the run directory on Kaggle.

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

*(filled from the Kaggle run: see `samples.txt` for the progression and `final_samples.txt`
for the final model; the README will be updated with the excerpt once the run finishes.)*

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
│   └── generate.py      # load checkpoint, sample with top-k/top-p + KV cache
├── configs/
│   ├── smoke-1m.json    # tiny config for CPU checks
│   ├── electron-25m.json# the trained model
│   └── electron-8b.json # scaling target (not runnable on free compute)
├── scripts/
│   └── build_kaggle.py  # packages code as Kaggle dataset + generates the training notebook
├── tests/
│   └── test_pipeline.py # CPU correctness checks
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

1. `python scripts/build_kaggle.py` — builds `kaggle/dataset/` (code) and `kaggle/kernel/`
   (notebook + metadata).
2. Create the dataset and push the kernel (see checker below).

```bash
kaggle datasets create -p kaggle/dataset --dir-mode zip
kaggle kernels push -p kaggle/kernel --accelerator NvidiaTeslaT4
kaggle kernels status uchitchakma/electron-train-25m
kaggle kernels output uchitchakma/electron-train-25m -p kaggle_output
```

The notebook: downloads TinyStories → trains the BPE tokenizer on a 40 MB sample →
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
fine-tuning someone else's model and calling it "from scratch". (Fine-tuning an open 8B as a
separate Phase-2 agent model is on the roadmap and will be labelled as such.)

---

## Roadmap

1. **Finish the 25M run**: capture final val loss/perplexity, samples, loss curve in this README.
2. **Instruction tuning (`sft.py`)**: chat template using `<|user|>`/`<|assistant|>`/`<|end|>`,
   supervised fine-tuning on a small instruction set → a tiny assistant.
3. **Scale the same code**: 125M → 350M (config change; bigger Kaggle/Lightning/rented GPU runs).
4. **Code data**: add Python/StarCoder subsets for multi-domain pretraining; measure transfer.
5. **Architecture experiments**: GQA vs MHA, RoPE theta, context extension to 2048+, data dedup.
6. **Phase 2 — 8B coding agent**: fine-tune an open 8B model (LoRA/QLoRA SFT + preference/RL
   on tool-use trajectories), served via vLLM/Ollama as an OpenCode provider — compared
   honestly against the from-scratch model.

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
