# Tiny DeepSeek — growing a from-scratch small model

Date: 2026-12-17
Status: draft for approval
Owner: Uchit Chakma + agent

## Intent

Build a from-scratch language model that borrows DeepSeek's *ideas* at a scale our
hardware can actually train, and grow it slowly over weeks instead of pretending we can
train a 671B MoE on a Kaggle T4.

The north star is a **tiny but powerful** model: an agentic coding assistant that can do
real project work (web apps, multi-file edits) while staying light enough to run on an
8 GB laptop. Parameters and tokens are records, not the goal; capability is. Today's rungs
(25M, 100M) are steps toward that, and the honest ceiling of free-compute from-scratch
training is around 1B; a 2B-class model would need rented GPUs.

The model must be ours end to end: our tokenizer, our architecture, our training loop,
our weights. No base-model fine-tuning.

## Why

The 25M TinyStories model proves the pipeline but is a toy. The next question is: how far
can a genuinely from-scratch model go on free compute if we spend the compute wisely?
The answer is mostly a data question, not an architecture question.

## Goals

- A ~100M dense model with a 32k tokenizer trained on a mixed general/code/math/story corpus.
- 5B tokens of training, resumable across Kaggle sessions (30h/week quota).
- Measurable improvement over the 25M baseline on held-out loss, generation quality and the
  12-task code benchmark.
- DeepSeek ideas added in stages where they pay off at small scale (MTP first, MoE later).
- Runs on an 8 GB Mac after training (fp16 ~200 MB; quantized later).

## Non-goals

- Matching DeepSeek-V3/R1 capability. At this scale that is not possible from scratch.
- Chat alignment / RL in this phase (a later SFT + preference stage on our own model).
- MoE in stage 1 (explicitly a later, optional experiment).
- Training on the user's laptop. Kaggle T4 only.

## Anti-goals

- A run that only "completes" without being evaluated.
- Architecture experiments that cannot be compared against a fixed dense baseline.
- Copying another model's weights under a from-scratch label.

## Constraints

- One free Kaggle T4 (16 GB), 30 GPU-hours per week.
- Kaggle sessions are capped at ~12h; training must checkpoint and resume.
- 8 GB M2 for inference and small local checks.
- Pure-Python BPE tokenizer (could be slow at 32k vocab; see risks).
- Disk: Kaggle working set is limited; stream and tokenize instead of storing raw text.

## Approaches considered

1. **Dense-first, DeepSeek-flavored (chosen).** ~100M dense, 32k tokenizer, 5B tokens,
   MTP added as an experiment. Most capability per compute at this scale.
2. **MoE from the start.** ~120M total / 30M active. Closer to DeepSeek, but routing is noisy
   at this scale and it needs more data; likely weaker than dense for the same compute.
3. **Grow the existing 25M.** Cheapest, but 4k vocab and old config cap quality early.

Approach 1 was picked with the user.

## Design

### Model (`configs/electron-100m.json`)

| Field | Value |
|---|---|
| vocab_size | 32768 |
| d_model | 768 |
| n_layers | 12 |
| n_heads | 12 (head_dim 64) |
| n_kv_heads | 4 |
| d_ff | 2048 |
| max_seq_len | 1024 |
| rope_theta | 10000.0 |
| tie_embeddings | true |
| **Parameters** | **100.68M** |

RMSNorm + RoPE + GQA + SwiGLU, same Electron blocks as the 25M model (already tested for
cached-vs-full equivalence and optimizer behavior in `tests/test_pipeline.py`).

### Tokenizer

- 32,768-token byte-level BPE trained on a ~20 MB mixed sample (same proportions as the corpus).
- Fallback: if pure-Python training exceeds ~45 minutes on Kaggle, use 16,384 instead and record why.
- Saved to `tokenizer.json` next to the data; uint16 token files are safe (vocab < 65536).

### Corpus and mix

Stream from public Hugging Face datasets (Kaggle internet is enabled), tokenize on the fly into
`train.bin` / `val.bin`, never storing the full raw text:

| Source | Share | Why |
|---|---|---|
| `HuggingFaceTB/smollm-corpus` → fineweb-edu-dedup | 70% | clean general English |
| `HuggingFaceTB/smollm-corpus` → python-edu | 15% | Python code |
| `roneneldan/TinyStories` (v2 GPT-4 cleaned) | 10% | simple, grammatical narrative |
| `HuggingFaceTB/smollm-corpus` → cosmopedia-v2 | 5% | textbook-style reasoning/math |

- Deduplicate at the document level where the source is not already deduped.
- Drop documents under 50 tokens or over 100k tokens.
- Hold out a fixed 20M-token validation slice from the same mix, never trained on.

### Training schedule

| Field | Value |
|---|---|
| Sequence length | 1024 |
| Batch × grad-accum | 16 × 4 = 65,536 tokens/step |
| Tokens | 1B first (15,259 steps), then continue to 5B (76,294 steps) |
| Optimizer | AdamW, weight decay 0.1, grad clip 1.0 |
| LR | 6e-4 peak, 1,000-step warmup, cosine to 10% |
| Precision | fp16 + GradScaler on T4 (existing `make_autocast`) |
| Checkpoint | every 500 steps → `latest.pt`; eval every 1000; samples every 2000 |

Estimated T4 throughput 20–25k tok/s → 1B tokens ≈ 12h, 5B ≈ 2 weeks of weekly quota.

### Cross-session checkpointing

New `scripts/sync_checkpoint.py`:
1. After a session, `kaggle kernels output` the run → download `latest.pt`.
2. Upload it as a new version of a private dataset (`uchitchakma/electron-ckpt`).
3. The next kernel mounts that dataset and starts `train.py --resume`.

This turns 12h sessions into one continuous multi-week run.

### Evaluation

Every run reports:
- Held-out cross-entropy/perplexity on the mixed validation slice.
- Fixed-prompt samples: story, general English, Python completion, math.
- The 12-task code benchmark (`electron/eval_code.py`) for a consistent (if low) number.
- Loss curve and tokens/sec in `metrics.csv`.

Success criteria: stable training over 1B tokens; clear perplexity win over the 25M
baseline; grammatical paragraphs and syntactically plausible Python by 1B tokens; visibly
better at 5B.

### Staging

- **Stage 1a:** dense 100M, 1B tokens. Stop, evaluate, fix problems.
- **Stage 1b:** resume to 5B tokens.
- **Stage 2 (experiment):** add multi-token prediction (MTP) head predicting token t+2,
  loss weight 0.3, compared at a fixed 500M-token budget against the dense baseline.
- **Stage 3 (optional):** MoE (8 experts, top-2) only if stage 2 is solid and quota allows.
- **Stage 4 (later):** chat SFT + small preference/RL stage on our own model.

### Deliverables

- `configs/electron-100m.json`
- `scripts/build_corpus.py` (streaming download → tokenizer → token binaries)
- `scripts/sync_checkpoint.py`
- A Kaggle training kernel for the 100M run in `scripts/build_kaggle.py`
- README section with the results table and samples
- All training code reused; `model.py`/`train.py` touched only for MTP in stage 2

## What's left to the builder

- Exact Hugging Face dataset config names and streaming API details.
- How to shard/parallelize tokenization (the 25M pipeline uses `tokenize_file` with workers).
- Kaggle disk management strategy during streaming.

## Resolved during the builder check (2026-12-17)

1. **Comparing against the 25M baseline.** Per-token perplexity is not comparable across
   tokenizers. All models are scored in **bits-per-byte** on the same held-out text slice
   (`bpb = loss_tokens * tokens / bytes`), which is tokenizer-independent. The 25M baseline is
   evaluated on the new mixed validation text with its own 4k tokenizer. The new run keeps its
   data in a separate directory (`data100m/`); the 25M tokenizer and `train.bin` are never
   overwritten and are archived in `runs/electron-25m/`.
2. **Throughput and memory are measured before committing.** First Kaggle session is a
   profiling run (~200M tokens) at seq 1024, micro-batch 16. Fallbacks in order: micro-batch 8
   with grad-accum 8, gradient checkpointing, seq 512. The token target is re-planned from the
   measured tok/s, not assumed.
3. **One cosine schedule over the full 76,294 steps.** The 1B-token checkpoint is a mid-schedule
   evaluation gate; the optimizer/LR state resumes exactly (LR is a function of the global
   step), so there is no LR jump and no second schedule.
4. **Checkpoint sync stays a local, documented step for now.** The kernel cannot be given
   Kaggle credentials safely by default. `sync_checkpoint.py` runs between sessions; automating
   it inside the kernel is a later option if the user wants to hand over API access.
5. **The code benchmark gets an `electron` backend.** `eval_code.py` loads an Electron
   checkpoint + tokenizer and uses the same raw ChatML-style prompt. Success is reported as
   **syntax-valid rate and tests-passed fraction**, not only binary pass@1, since 0/12 is
   expected at this scale.
6. **MTP protocol.** A shared dense checkpoint is trained to 500M tokens; then two 250M-token
   continuations (dense vs. MTP) use identical data order and schedule. The MTP head is a
   separate linear head initialized from the LM head, trained with weight 0.3, and discarded at
   inference.
7. **Encoding speed is measured up front.** Before building the full corpus, encode a 5 MB
   sample and measure tokens/s. If it is below ~1M tok/s, drop to 16k vocabulary or optimize
   the merge loop; this is decided before any multi-hour tokenization run.

After these, no question is left that only the user can answer.
- Whether MTP is implemented as an extra head on the last hidden state or a full
  sequential block (a simplified head is the plan).

## Risks

| Risk | Mitigation |
|---|---|
| 32k BPE training is slow in pure Python | 20 MB sample; 45-min timeout → fall back to 16k |
| Kaggle session limit breaks the run | checkpoint sync every session; resumable train.py |
| Streaming download too slow / quota | start with 1B tokens; cache tokenized bins in a dataset |
| T4 fp16 instability at 100M | existing GradScaler path; clip 1.0; monitor loss for divergence |
| Overweight on TinyStories | fixed 10% mix; eval on the mixed slice, not stories alone |
| MTP added too early hides baseline issues | stage 2 only after stage 1b is evaluated |
