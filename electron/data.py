"""Corpus download and tokenization into flat uint16 token files.

Training reads a memory-mapped array of token ids: one uint16 per token.
That is the same on-disk format nanoGPT uses, and it means the dataset can be
larger than RAM and random access is essentially free.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from .tokenizer import BPETokenizer

_WORKER_TOK: dict[str, BPETokenizer] = {}


def _init_worker(tok_path: str) -> None:
    _WORKER_TOK["tok"] = BPETokenizer.load(tok_path)


def _tokenize_range(job: tuple[str, int, int]) -> np.ndarray:
    path, start, end = job
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    ids = _WORKER_TOK["tok"].encode(data.decode("utf-8", errors="ignore"))
    return np.asarray(ids, dtype=np.uint16)


def download(url: str, dest: str | Path, chunk_bytes: int = 1 << 20) -> Path:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[data] already downloaded: {dest} ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[data] downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        last = time.time()
        while True:
            buf = r.read(chunk_bytes)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if time.time() - last > 2:
                pct = f"{100*done/total:5.1f}%" if total else f"{done/1e6:.0f} MB"
                print(f"[data]   {pct}  ({done/1e6:.0f} MB)")
                last = time.time()
    tmp.rename(dest)
    print(f"[data] done: {dest.stat().st_size/1e6:.1f} MB")
    return dest


def _byte_ranges(path: Path, max_bytes: int | None, chunk_bytes: int) -> list[tuple[str, int, int]]:
    size = path.stat().st_size
    if max_bytes:
        size = min(size, max_bytes)
    ranges: list[tuple[str, int, int]] = []
    start = 0
    with open(path, "rb") as f:
        while start < size:
            end = min(start + chunk_bytes, size)
            if end < size:
                f.seek(end)
                probe = f.read(1 << 20)
                nl = probe.find(b"\n")
                end = end + nl + 1 if nl != -1 else size
            ranges.append((str(path), start, end))
            start = end
    return ranges


def tokenize_file(text_path: str | Path, tokenizer: BPETokenizer, out_path: str | Path,
                  max_bytes: int | None = None, workers: int | None = None,
                  chunk_mb: int = 8) -> dict:
    """Tokenize a text file in parallel and write a .bin of uint16 ids."""
    text_path, out_path = Path(text_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok_path = out_path.with_suffix(".tok.json")
    tokenizer.save(tok_path)

    ranges = _byte_ranges(text_path, max_bytes, chunk_mb << 20)
    workers = workers or max(1, (os.cpu_count() or 2))
    print(f"[tokenize] {text_path.name}: {sum(e-s for _,s,e in ranges)/1e6:.0f} MB "
          f"in {len(ranges)} chunks on {workers} workers")

    t0 = time.time()
    total = 0
    with open(out_path, "wb") as out:
        if workers == 1:
            _init_worker(str(tok_path))
            for i, job in enumerate(ranges):
                arr = _tokenize_range(job)
                arr.tofile(out)
                total += len(arr)
                print(f"[tokenize]   chunk {i+1}/{len(ranges)}  tokens={total/1e6:.1f}M")
        else:
            with mp.Pool(workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
                for i, arr in enumerate(pool.imap(_tokenize_range, ranges)):
                    arr.tofile(out)
                    total += len(arr)
                    print(f"[tokenize]   chunk {i+1}/{len(ranges)}  tokens={total/1e6:.1f}M")
    elapsed = time.time() - t0
    meta = {
        "tokens": total,
        "vocab_size": tokenizer.vocab_size,
        "source": str(text_path),
        "bytes": sum(e - s for _, s, e in ranges),
        "tokenizer": str(tok_path),
        "seconds": round(elapsed, 1),
        "tokens_per_second": round(total / max(elapsed, 1e-9)),
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[tokenize] wrote {total/1e6:.1f}M tokens in {elapsed/60:.1f} min "
          f"({meta['tokens_per_second']:,} tok/s) -> {out_path}")
    return meta


class TokenDataset:
    """Random fixed-length windows from a memmapped token file.

    `start` / `end` select a shard (in tokens), so distributed workers can train
    on disjoint slices of the same corpus.
    """

    def __init__(self, path: str | Path, seq_len: int, start: int = 0, end: int | None = None):
        self.path = str(path)
        self.seq_len = seq_len
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.start = max(0, int(start))
        self.end = len(self.data) if end is None else min(int(end), len(self.data))
        self.n_tokens = self.end - self.start
        if self.n_tokens < seq_len + 2:
            raise ValueError(f"{path} shard [{self.start}:{self.end}] has only {self.n_tokens} tokens")

    def get_batch(self, batch_size: int, device, generator=None):
        import torch

        max_start = self.n_tokens - self.seq_len - 1
        starts = torch.randint(0, max_start, (batch_size,), generator=generator).tolist()
        x = np.stack([self.data[self.start + s:self.start + s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[self.start + s + 1:self.start + s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


class MaskedTokenDataset:
    """Windows over packed SFT ids with an assistant-only target mask.

    `mask` is 1 where the *target* token belongs to the assistant, so targets
    outside assistant spans become -100, which Electron.forward's
    cross_entropy already ignores.
    """

    def __init__(self, path: str | Path, mask_path: str | Path, seq_len: int,
                 start: int = 0, end: int | None = None):
        self.data = np.memmap(str(path), dtype=np.uint16, mode="r")
        self.mask = np.memmap(str(mask_path), dtype=np.uint8, mode="r")
        if len(self.data) != len(self.mask):
            raise ValueError(
                f"ids and mask differ in length: {len(self.data)} vs {len(self.mask)}")
        self.seq_len = seq_len
        self.start = max(0, int(start))
        self.end = len(self.data) if end is None else min(int(end), len(self.data))
        self.n_tokens = self.end - self.start
        if self.n_tokens < seq_len + 2:
            raise ValueError(f"shard [{self.start}:{self.end}] has only {self.n_tokens} tokens")

    def get_batch(self, batch_size: int, device, generator=None):
        import torch

        max_start = self.n_tokens - self.seq_len - 1
        for _ in range(10):
            starts = torch.randint(0, max_start, (batch_size,), generator=generator).tolist()
            xs, ys = [], []
            for s in starts:
                base = self.start + s
                x = self.data[base:base + self.seq_len].astype(np.int64)
                y = self.data[base + 1:base + 1 + self.seq_len].astype(np.int64)
                m = self.mask[base + 1:base + 1 + self.seq_len]
                y[m == 0] = -100
                xs.append(x)
                ys.append(y)
            if (np.stack(ys) > -100).any():
                break
        return (torch.from_numpy(np.stack(xs)).to(device),
                torch.from_numpy(np.stack(ys)).to(device))


def shard_range(total_tokens: int, shard_index: int, num_shards: int) -> tuple[int, int]:
    """Even [start, end) token range for one worker (last shard takes the remainder)."""
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"invalid shard {shard_index}/{num_shards}")
    per = total_tokens // num_shards
    start = shard_index * per
    end = total_tokens if shard_index == num_shards - 1 else start + per
    return start, end


def prepare_tinystories(data_dir: str | Path, tokenizer: BPETokenizer,
                        max_train_mb: int | None = None,
                        max_val_mb: int | None = None,
                        workers: int | None = None) -> dict:
    """Download TinyStories (v2, GPT-4 cleaned) and tokenize train/val splits."""
    data_dir = Path(data_dir)
    base = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
    train_txt = download(f"{base}/TinyStoriesV2-GPT4-train.txt", data_dir / "TinyStoriesV2-train.txt")
    val_txt = download(f"{base}/TinyStoriesV2-GPT4-valid.txt", data_dir / "TinyStoriesV2-valid.txt")
    train_meta = tokenize_file(train_txt, tokenizer, data_dir / "train.bin",
                               max_bytes=(max_train_mb << 20) if max_train_mb else None,
                               workers=workers)
    val_meta = tokenize_file(val_txt, tokenizer, data_dir / "val.bin",
                             max_bytes=(max_val_mb << 20) if max_val_mb else None,
                             workers=workers)
    return {"train": train_meta, "val": val_meta}
