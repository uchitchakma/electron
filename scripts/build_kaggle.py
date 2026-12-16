"""Build the Kaggle dataset (code zip) and training notebook from this repo."""

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = ROOT / "kaggle"
USERNAME = "uchitchakma"


def build_dataset() -> None:
    out = KAGGLE / "dataset"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    zip_path = out / "electron_code.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("electron", "configs", "scripts"):
            for p in sorted((ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(ROOT))
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": "Electron Code",
        "id": f"{USERNAME}/electron-code",
        "licenses": [{"name": "CC0-1.0"}],
    }, indent=2))
    print(f"[kaggle] dataset ready: {zip_path} ({zip_path.stat().st_size/1024:.1f} KB)")


def _code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": [l + "\n" for l in src.strip("\n").split("\n")]}


def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in src.strip("\n").split("\n")]}


def build_kernel(max_steps: int = 14000, max_hours: float = 9.0) -> None:
    out = KAGGLE / "kernel"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron 25M — from-scratch training run on Kaggle GPU\n\n"
            "Pipeline: download TinyStories → train 4K BPE tokenizer → tokenize corpus → "
            "pretrain a 24.6M-parameter Llama-style transformer → save checkpoints and samples."),
        _code("""
import os, sys, time, subprocess, json, glob
from pathlib import Path

os.chdir('/kaggle/working')
inp = '/kaggle/input'
listing = []
for root, dirs, files in os.walk(inp):
    if root.count(os.sep) <= 4:
        listing.append((root, dirs[:8], files[:8]))
        if len(listing) > 25:
            break
print('INPUT TREE:', listing)

hits = glob.glob(f'{inp}/**/electron/train.py', recursive=True)
print('code hits:', hits)
assert hits, 'electron code dataset not mounted'
PROJ = str(Path(hits[0]).parent.parent)
print('PROJ =', PROJ)
sys.path.insert(0, PROJ)
DATA = Path('/kaggle/working/data'); DATA.mkdir(exist_ok=True)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _md("## Step 1 — corpus + tokenizer\nDownload TinyStories (v2, GPT-4 cleaned) and learn a byte-level BPE vocabulary from a 40 MB sample."),
        _code("""
from electron.tokenizer import BPETokenizer
from electron.data import download, tokenize_file

base = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main"
train_txt = download(f"{base}/TinyStoriesV2-GPT4-train.txt", DATA / "TinyStoriesV2-train.txt")
val_txt = download(f"{base}/TinyStoriesV2-GPT4-valid.txt", DATA / "TinyStoriesV2-valid.txt")

with open(train_txt, "rb") as f:
    sample = f.read(40_000_000).decode("utf-8", errors="ignore")
t0 = time.time()
tok = BPETokenizer().train(sample, vocab_size=4096, verbose=True)
tok.save(DATA / "tokenizer.json")
print(f"tokenizer trained in {time.time()-t0:.1f}s: {tok}")
"""),
        _md("## Step 2 — tokenize the whole corpus\nTurns ~2.2 GB of text into flat uint16 token files the trainer can memory-map."),
        _code("""
meta_train = tokenize_file(train_txt, tok, DATA / "train.bin", workers=4)
meta_val = tokenize_file(val_txt, tok, DATA / "val.bin", workers=4)
train_txt.unlink(missing_ok=True); val_txt.unlink(missing_ok=True)
print(json.dumps({"train": meta_train, "val": meta_val}, indent=2))
"""),
        _md("## Step 3 — train the 25M model\nResumable loop: checkpoints every 500 steps, validation perplexity every 500, sample generations every 1000."),
        _code(f"""
cfg = json.loads(Path(f'{{PROJ}}/configs/electron-25m.json').read_text())
cfg['train'].update({{
    'data': str(DATA / 'train.bin'),
    'val_data': str(DATA / 'val.bin'),
    'tokenizer': str(DATA / 'tokenizer.json'),
    'max_steps': {max_steps},
}})
Path('/kaggle/working/config_kaggle.json').write_text(json.dumps(cfg, indent=2))

env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
r = subprocess.run([sys.executable, '-m', 'electron.train',
                    '--config', '/kaggle/working/config_kaggle.json',
                    '--out', '/kaggle/working/run',
                    '--max-hours', '{max_hours}'], env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Step 4 — the model speaks\nSamples written during training (watch them go from gibberish to stories)."),
        _code("""
for name in ('samples.txt', 'final_samples.txt'):
    p = Path('/kaggle/working/run') / name
    if p.exists():
        text = p.read_text()
        print(f'===== {name} ({len(text)} chars) =====')
        print(text[-4000:])
"""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    (out / "train_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-train-25m",
        "title": "Electron Train 25M",
        "code_file": "train_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USERNAME}/electron-code"],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] kernel ready: {out}")


if __name__ == "__main__":
    build_dataset()
    build_kernel()
