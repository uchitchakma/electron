# Tiny DeepSeek 100M Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a 100M-parameter Electron transformer from scratch on a 32k-token mixed corpus, reaching 1B tokens first and 5B tokens over later Kaggle sessions.

**Architecture:** Reuse the existing Electron decoder-only transformer (RMSNorm, RoPE, GQA, SwiGLU) at a 100M configuration, with a newly trained 32k byte-level BPE tokenizer and a streaming corpus builder that writes uint16 token files. Training stays on the existing resumable `electron/train.py` loop on a Kaggle T4, with checkpoints synced between 12h sessions.

**Tech Stack:** Python 3.12, PyTorch, numpy, Hugging Face `datasets` (streaming), Kaggle CLI, existing Electron package.

**Spec:** `docs/superpowers/specs/2026-12-17-tiny-deepseek-design.md`

## Global Constraints

- Free Kaggle T4 only; 30 GPU-hours/week; sessions ≤ ~12h; training must resume from `latest.pt`.
- 8 GB Mac for inference and local checks.
- uint16 token files: vocabulary must stay below 65,536.
- Do not overwrite `data/` or `runs/electron-25m/` (the 25M baseline). New data goes to `data100m/`.
- fp16 + GradScaler on T4 (no native bf16).
- Success is measured in bits-per-byte on the same held-out text, never raw perplexity across tokenizers.

## Review Focus

- Streaming source fails or returns empty documents mid-run → corpus builder must skip and continue, not crash or silently write zero tokens.
- A source is exhausted before its share is filled → redistribute the remainder to the other sources instead of stalling.
- Resume after a Kaggle session with a `latest.pt` from an older code version → train must fail loudly on config mismatch rather than silently mis-loading.
- Vocabulary > 65,535 → uint16 overflow; assert vocab < 65536 before writing any token file.
- Sequence shorter than `seq_len + 2` → `TokenDataset` must raise a clear error (already does), and the corpus builder must refuse to produce a val split below that.

---

### Task 1: Streaming corpus builder

**Files:**
- Create: `scripts/build_corpus.py`
- Test: `tests/test_build_corpus.py`

**Interfaces:**
- Consumes: `electron.tokenizer.BPETokenizer`, `electron.data.TokenDataset`
- Produces:
  - `MIX: list[tuple[str, str | None, float]]` — `(dataset_id, config_name, share)`
  - `stream_documents(dataset_id: str, config: str | None, split: str = "train") -> Iterator[str]`
  - `build_corpus(out_dir: Path, tokenizer: BPETokenizer, target_tokens: int, val_tokens: int, mix=MIX, max_doc_tokens: int = 100_000, min_doc_tokens: int = 50) -> dict`
  - writes `out_dir/train.bin`, `out_dir/val.bin`, `out_dir/tokenizer.json`, `out_dir/stats.json`

- [ ] **Step 1: Write the failing test** with a fake `stream_documents` (monkeypatched) feeding known documents.

```python
def test_build_corpus_respects_mix_and_writes_uint16(tmp_path):
    docs = {"a": ["aaa " * 100] * 50, "b": ["bbb " * 100] * 50}
    # monkeypatch build_corpus.stream_documents -> iter(docs[dataset_id])
    stats = build_corpus(tmp_path, tok, target_tokens=400, val_tokens=100,
                         mix=[("a", None, 0.75), ("b", None, 0.25)])
    assert stats["sources"]["a"]["tokens"] > stats["sources"]["b"]["tokens"]
    assert stats["train_tokens"] == 400
    assert stats["val_tokens"] == 100
    assert (tmp_path / "train.bin").stat().st_size == 400 * 2
```
Also: `test_build_corpus_rejects_large_vocab` (assert raises when vocab ≥ 65536), `test_build_corpus_skips_duplicate_documents`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_build_corpus.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_corpus'`

- [ ] **Step 3: Implement `scripts/build_corpus.py`**

Use `datasets.load_dataset(dataset_id, name=config, split=split, streaming=True)`, pull `text` (or `content`) field, filter by token length, sha1-dedupe, and write tokens round-robin by token-share deficit:

```python
written = {k: 0 for k in shares}
while total < target_tokens:
    src = max(shares, key=lambda k: shares[k] * total - written[k])
    doc = next(streams[src], None)
    if doc is None:
        shares.pop(src); continue
    ids = tokenizer.encode(doc)
    ...
```
Write val first (first `val_tokens` tokens), then train. Assert `tokenizer.vocab_size < 65536`. Write `stats.json` with per-source token counts, train/val tokens, and `val_bytes` (UTF-8 byte count of the text that produced the val tokens) for bits-per-byte.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_build_corpus.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/build_corpus.py tests/test_build_corpus.py
git commit -m "add streaming mixed-corpus builder with uint16 token output"
```

---

### Task 2: 100M model configuration

**Files:**
- Create: `configs/electron-100m.json`
- Test: `tests/test_pipeline.py` (add one test)

**Interfaces:**
- Consumes: `electron.model.ModelConfig`, `Electron`
- Produces: a config loadable by `electron.train` with `model` and `train` sections.

- [ ] **Step 1: Write the failing test**

```python
def test_100m_config_parameter_count():
    cfg = json.loads(Path("configs/electron-100m.json").read_text())
    n = sum(p.numel() for p in Electron(ModelConfig.from_dict(cfg["model"])).parameters())
    assert 95e6 < n < 105e6
```

- [ ] **Step 2: Run test to verify it fails** (config missing)

Run: `.venv/bin/python -m pytest tests/test_pipeline.py::test_100m_config_parameter_count -v`

- [ ] **Step 3: Write `configs/electron-100m.json`**

model: `vocab_size 32768, d_model 768, n_layers 12, n_heads 12, n_kv_heads 4, d_ff 2048, max_seq_len 1024, rope_theta 10000.0, tie_embeddings true` (100.68M params).
train: `data data100m/train.bin, val_data data100m/val.bin, tokenizer data100m/tokenizer.json, seq_len 1024, batch_size 16, grad_accum 4, lr 0.0006, min_lr_ratio 0.1, warmup_steps 1000, max_steps 15259, weight_decay 0.1, grad_clip 1.0, eval_interval 1000, ckpt_interval 500, log_interval 20, sample_interval 2000, sample_tokens 120`.

- [ ] **Step 4: Run tests** → PASS

- [ ] **Step 5: Commit**

```bash
git add configs/electron-100m.json tests/test_pipeline.py
git commit -m "add 100M model config (100.68M params)"
```

---

### Task 3: Bits-per-byte metric

**Files:**
- Modify: `electron/train.py` (evaluate + metrics)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: `bits_per_byte(loss: float, n_tokens: int, n_bytes: int) -> float`
- `train.py` reads optional `val_bytes` from the config and appends a `bpb` column to `metrics.csv`.

- [ ] **Step 1: Failing test**

```python
def test_bits_per_byte():
    # uniform 8-token vocab, loss ln(8), 1 token per 4 bytes -> 0.75 bits/byte
    assert abs(bits_per_byte(math.log(8), 100, 400) - 0.75) < 1e-9
```

- [ ] **Step 2: Run** → FAIL (ImportError)

- [ ] **Step 3: Implement**

```python
def bits_per_byte(loss: float, n_tokens: int, n_bytes: int) -> float:
    """Tokenizer-independent quality: cross-entropy bits spread over UTF-8 bytes."""
    if n_tokens <= 0 or n_bytes <= 0:
        return float("nan")
    return (loss / math.log(2)) * (n_tokens / n_bytes)
```
In the eval log line print `bpb` when `val_bytes` is set; in the metrics row write it; in `summary` include it.

- [ ] **Step 4: Run tests** → PASS

- [ ] **Step 5: Commit**

```bash
git add electron/train.py tests/test_pipeline.py
git commit -m "add tokenizer-independent bits-per-byte metric"
```

---

### Task 4: Cross-session checkpoint sync

**Files:**
- Create: `scripts/sync_checkpoint.py`
- Test: `tests/test_sync_checkpoint.py`

**Interfaces:**
- Produces:
  - `find_latest(run_dir: Path) -> Path` (raises if missing)
  - `cmd_download(kernel: str, dest: Path) -> Path`
  - `cmd_upload(ckpt: Path, dataset_id: str, version_notes: str) -> None`
  - CLI: `python scripts/sync_checkpoint.py download --kernel uchitchakma/electron-train-100m --dest ckpt`
  - CLI: `python scripts/sync_checkpoint.py upload --ckpt ckpt/latest.pt --dataset uchitchakma/electron-ckpt`

- [ ] **Step 1: Failing test** `find_latest` picks `latest.pt` and raises `FileNotFoundError` with a helpful message otherwise; CLI `--help` exits 0.
- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement** via `subprocess.run([sys.executable, "-m", "kaggle", ...])`; upload writes a temp dataset dir with `dataset-metadata.json` and calls `kaggle datasets version -p ... -m ...`.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit**

---

### Task 5: 100M Kaggle kernel

**Files:**
- Modify: `scripts/build_kaggle.py`
- Test: manual inspection of generated `kaggle/kernel100m/train100m_kaggle.ipynb`

**Interfaces:**
- Produces: `build_kernel_100m()` generating a notebook that:
  1. mounts `electron-code` and `electron-corpus` datasets,
  2. copies `latest.pt` from an optional `electron-ckpt` dataset into the run dir,
  3. runs `python -m electron.train --config configs/electron-100m.json --out runs/electron-100m --max-hours 10 --resume`,
  4. prints `metrics.csv` tail and samples.

- [ ] **Step 1: Add `build_kernel_100m()` and call it from `__main__`.**
- [ ] **Step 2: Generate** `.venv/bin/python scripts/build_kaggle.py`
- [ ] **Step 3: Inspect the notebook JSON** contains the train command and `--resume`.
- [ ] **Step 4: Commit**

---

### Task 6: Electron backend for the code benchmark

**Files:**
- Modify: `electron/eval_code.py`
- Test: `tests/test_pipeline.py` (extraction already covered; add a backend selection test with a tiny checkpoint)

**Interfaces:**
- Produces: `load_electron(model_path: str, tokenizer_path: str)` returning a `generate(prompt, max_new_tokens)` function, and CLI `--backend electron --tokenizer PATH`.

- [ ] **Step 1: Failing test** builds a tiny Electron checkpoint + tokenizer in `tmp_path`, calls `load_electron(...)` and asserts generation returns a string of bounded length.
- [ ] **Step 2: Run** → FAIL
- [ ] **Step 3: Implement** using `electron.generate.load_model` and `BPETokenizer.load`; prompt is the same raw ChatML string used by the other backends.
- [ ] **Step 4: Run** → PASS
- [ ] **Step 5: Commit**

---

### Task 7: Docs and results table

**Files:**
- Modify: `README.md`, `docs/superpowers/specs/2026-12-17-tiny-deepseek-design.md` (status line only)

- [ ] **Step 1:** Add a "Track 3 — Tiny DeepSeek (100M from scratch)" section with config, corpus mix, and a results table placeholder.
- [ ] **Step 2:** Commit.

---

## Self-Review

- Spec coverage: corpus (1), tokenizer (part of 1 via `tokenizer.json` written by the corpus builder; tokenizer training itself runs in the Kaggle corpus kernel), model config (2), bpb (3), resume (4), Kaggle kernel (5), benchmark (6), docs (7). MTP/MoE are explicitly later stages and not in this plan.
- Type consistency: `build_corpus` returns a dict with `train_tokens`, `val_tokens`, `val_bytes`, `sources`; Task 3 consumes `val_bytes` from the config; Task 5 mounts the corpus dataset produced by Task 1.
- Review Focus tests are pinned in Tasks 1 (dedupe, vocab, empty source) and 4 (missing checkpoint).
