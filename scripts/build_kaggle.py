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


def build_finetune_kernel(base_model: str = "Qwen/Qwen3-1.7B", epochs: float = 2.0,
                          max_hours: float = 8.0) -> None:
    """Electron-Coder: LoRA SFT of a small open base -> GGUF Q4_K_M for low-RAM use."""
    out = KAGGLE / "finetune"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron-Coder 1.7B — LoRA SFT + GGUF export\n\n"
            f"Base model: `{base_model}` → curated agentic-coding / tool-calling / reasoning SFT → "
            "merged fp16 → GGUF Q4_K_M for low-RAM devices."),
        _code("""
import os, sys, glob, json
from pathlib import Path

os.chdir('/kaggle/working')
hits = glob.glob('/kaggle/input/**/electron/sft.py', recursive=True)
assert hits, 'electron code dataset not mounted'
PROJ = str(Path(hits[0]).parent.parent)
sys.path.insert(0, PROJ)
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _md("## Step 1 — install fine-tuning libraries\nKaggle's image may predate Qwen3 support; upgrade transformers/peft/datasets."),
        _code("""
import subprocess, sys
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                    'transformers>=4.51.0', 'peft', 'accelerate', 'datasets', 'huggingface_hub', 'pyarrow'])
print('pip exit code:', r.returncode)
import transformers, peft, datasets
print('transformers', transformers.__version__, '| peft', peft.__version__, '| datasets', datasets.__version__)
"""),
        _md("## Step 2 — build the SFT dataset\nFour open sources normalized to one chat schema: SWE-agent trajectories, Hermes tool-calling, OpenCodeReasoning-2, OpenThoughts-114k."),
        _code("""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
r = subprocess.run([sys.executable, f'{PROJ}/scripts/build_sft_data.py', '--out', 'sft'], env=env)
print('data build exit code:', r.returncode)
print(Path('sft/stats.json').read_text() if Path('sft/stats.json').exists() else 'NO STATS')
"""),
        _md("## Step 3 — LoRA fine-tune\nAssistant-only loss, ChatML format, fp16 + GradScaler on T4, validation + sample generations, then merge."),
        _code(f"""
r = subprocess.run([sys.executable, '-m', 'electron.sft',
                    '--model', '{base_model}',
                    '--train', 'sft/train.jsonl', '--val', 'sft/val.jsonl',
                    '--out', 'runs/coder-sft',
                    '--epochs', '{epochs}', '--batch-size', '4', '--grad-accum', '4',
                    '--max-seq-len', '1024', '--lr', '1e-4', '--lora-r', '16', '--lora-alpha', '32',
                    '--max-hours', '{max_hours}'], env=env)
print('sft exit code:', r.returncode)
"""),
        _md("## Step 4 — sample generations & metrics"),
        _code("""
for name in ('samples.txt', 'summary.json', 'metrics.csv'):
    p = Path('runs/coder-sft') / name
    if p.exists():
        text = p.read_text()
        print(f'===== {name} =====')
        print(text[-3500:])
"""),
        _md("## Step 5 — export GGUF (Q4_K_M) for low-RAM laptops\nClone llama.cpp, convert the merged model to GGUF, build `llama-quantize`, quantize to Q4_K_M, then free disk."),
        _code("""
import subprocess, shutil, os
try:
    os.makedirs('gguf', exist_ok=True)
    if not os.path.exists('llama.cpp'):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', 'llama.cpp'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf', 'sentencepiece', 'protobuf', 'numpy', 'safetensors'], check=False)
    f16 = 'gguf/electron-coder-1.7b-f16.gguf'
    q4 = 'gguf/electron-coder-1.7b-Q4_K_M.gguf'
    subprocess.run([sys.executable, 'llama.cpp/convert_hf_to_gguf.py', 'runs/coder-sft/merged',
                    '--outtype', 'f16', '--outfile', f16], check=True)
    subprocess.run(['cmake', '-S', 'llama.cpp', '-B', 'llama.cpp/build', '-DLLAMA_CURL=OFF', '-DGGML_NATIVE=OFF'], check=True)
    subprocess.run(['cmake', '--build', 'llama.cpp/build', '--target', 'llama-quantize', '-j', '4'], check=True)
    qbin = 'llama.cpp/build/bin/llama-quantize'
    if not os.path.exists(qbin):
        qbin = 'llama.cpp/llama-quantize'
    subprocess.run([qbin, f16, q4, 'Q4_K_M'], check=True)
    print('GGUF files:', [(f, round(os.path.getsize('gguf/' + f) / 1e6, 1)) for f in os.listdir('gguf')])
    if os.path.exists(q4) and os.path.getsize(q4) > 100e6:
        # keep output small: the adapter + Q4_K_M are enough; merged/f16 can be re-derived
        shutil.rmtree('llama.cpp', ignore_errors=True)
        if os.path.exists(f16):
            os.remove(f16)
        shutil.rmtree('runs/coder-sft/merged', ignore_errors=True)
        print('cleaned build artifacts to keep output small')
except Exception as e:
    import traceback; traceback.print_exc()
    print('GGUF export failed:', type(e).__name__, e)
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
    (out / "finetune_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-coder-sft-1-7b",
        "title": "Electron Coder SFT 1.7B",
        "code_file": "finetune_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USERNAME}/electron-code"],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] finetune kernel ready: {out}")


def build_ablate_kernel(adapter_dataset: str = f"{USERNAME}/electron-coder-adapter") -> None:
    """Electron-Coder Uncensored: load base+adapter -> refusal-direction ablation -> GGUF Q4_K_M."""
    out = KAGGLE / "ablate"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron-Coder Uncensored — refusal-direction ablation + GGUF export\n\n"
            "Loads the fine-tuned LoRA adapter onto Qwen3-1.7B, merges it, extracts per-layer "
            "refusal directions from AdvBench vs. Alpaca prompts, orthogonalises the residual-writing "
            "weights, measures refusal before/after, then exports GGUF Q4_K_M."),
        _code("""
import os, sys, glob, json
from pathlib import Path

os.chdir('/kaggle/working')
hits = glob.glob('/kaggle/input/**/electron/ablate.py', recursive=True)
assert hits, 'electron code dataset not mounted'
PROJ = str(Path(hits[0]).parent.parent)
sys.path.insert(0, PROJ)
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _code("""
import subprocess, sys
for pkg in ('transformers>=4.51.0', 'peft', 'accelerate', 'gguf', 'sentencepiece', 'protobuf'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', pkg], check=False)
import transformers, peft
print('transformers', transformers.__version__, '| peft', peft.__version__)
"""),
        _md("## Step 1 — find the adapter and ablate"),
        _code(f"""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
adapter_dirs = glob.glob('/kaggle/input/**/adapter_final', recursive=True) or glob.glob('/kaggle/input/**/*adapter*', recursive=True)
print('adapter candidates:', adapter_dirs[:5])
adapter = adapter_dirs[0]
print('using adapter:', adapter)
r = subprocess.run([sys.executable, '-m', 'electron.ablate',
                    '--model', 'Qwen/Qwen3-1.7B', '--adapter', adapter,
                    '--out', 'ablated', '--max-prompts', '200', '--eval-prompts', '40'], env=env)
print('ablate exit code:', r.returncode)
print(Path('ablated/ablation_summary.json').read_text() if Path('ablated/ablation_summary.json').exists() else 'NO SUMMARY')
"""),
        _md("## Step 2 — export GGUF Q4_K_M"),
        _code("""
import subprocess, shutil, os
try:
    os.makedirs('gguf', exist_ok=True)
    if not os.path.exists('llama.cpp'):
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', 'llama.cpp'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf', 'sentencepiece', 'protobuf', 'numpy', 'safetensors'], check=False)
    f16 = 'gguf/electron-coder-1.7b-uncensored-f16.gguf'
    q4 = 'gguf/electron-coder-1.7b-uncensored-Q4_K_M.gguf'
    subprocess.run([sys.executable, 'llama.cpp/convert_hf_to_gguf.py', 'ablated',
                    '--outtype', 'f16', '--outfile', f16], check=True)
    subprocess.run(['cmake', '-S', 'llama.cpp', '-B', 'llama.cpp/build', '-DLLAMA_CURL=OFF', '-DGGML_NATIVE=OFF'], check=True)
    subprocess.run(['cmake', '--build', 'llama.cpp/build', '--target', 'llama-quantize', '-j', '4'], check=True)
    qbin = 'llama.cpp/build/bin/llama-quantize'
    if not os.path.exists(qbin):
        qbin = 'llama.cpp/llama-quantize'
    subprocess.run([qbin, f16, q4, 'Q4_K_M'], check=True)
    print('GGUF files:', [(f, round(os.path.getsize('gguf/' + f) / 1e6, 1)) for f in os.listdir('gguf')])
    if os.path.exists(q4) and os.path.getsize(q4) > 100e6:
        shutil.rmtree('llama.cpp', ignore_errors=True)
        if os.path.exists(f16):
            os.remove(f16)
        shutil.rmtree('ablated', ignore_errors=True)
        print('cleaned build artifacts to keep output small')
except Exception as e:
    import traceback; traceback.print_exc()
    print('GGUF export failed:', type(e).__name__, e)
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
    (out / "ablate_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-coder-uncensored",
        "title": "Electron Coder Uncensored",
        "code_file": "ablate_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USERNAME}/electron-code", adapter_dataset],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] ablate kernel ready: {out}")


if __name__ == "__main__":
    build_dataset()
    build_kernel()
    build_finetune_kernel()
    build_ablate_kernel()
