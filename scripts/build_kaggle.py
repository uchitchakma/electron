"""Build the Kaggle dataset (code zip) and training notebook from this repo."""

import json
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = ROOT / "kaggle"
# Override for account rotation: KAGGLE_USERNAME=<friend-account> python scripts/build_kaggle.py
USERNAME = os.environ.get("KAGGLE_USERNAME") or "uchitchakma"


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


def build_kernel_100m(ckpt_dataset: str | None = None, corpus_dataset: str | None = None,
                      target_tokens: int = 1_000_000_000,
                      max_hours: float = 8.0) -> None:
    """100M 'tiny DeepSeek' run: build the mixed corpus, then train, in one session.

    Reuses the existing training loop. The corpus is written to /kaggle/working so
    the same session can start training immediately; later sessions mount it as a
    dataset and resume from a synced checkpoint.
    """
    out = KAGGLE / "kernel100m"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    resume = ""
    if ckpt_dataset:
        resume = f"""
ckpts = glob.glob('/kaggle/input/**/latest.pt', recursive=True)
if ckpts:
    Path('runs/electron-100m').mkdir(parents=True, exist_ok=True)
    shutil.copy(ckpts[0], 'runs/electron-100m/latest.pt')
    print('resuming from', ckpts[0])
"""
    if corpus_dataset:
        corpus_src = """
found = glob.glob('/kaggle/input/**/train.bin', recursive=True)
assert found, 'corpus dataset not mounted'
src = Path(found[0]).parent
Path('data100m').mkdir(exist_ok=True)
for name in ('train.bin', 'val.bin', 'tokenizer.json', 'stats.json'):
    if (src / name).exists():
        shutil.copy(src / name, Path('data100m') / name)
print('corpus mounted from', src)
"""
    else:
        corpus_src = f"""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
r = subprocess.run([sys.executable, f'{{PROJ}}/scripts/build_corpus.py',
                    '--out', 'data100m',
                    '--target-tokens', '{target_tokens}',
                    '--val-tokens', '20000000',
                    '--vocab-size', '32768'], env=env)
print('corpus exit code:', r.returncode)
"""
    cells = [
        _md("# Electron-100M — tiny DeepSeek, from scratch\n\n"
            "Stream a mixed public corpus → 32k tokenizer → uint16 token files → "
            "train the 100.68M Electron transformer. Every weight starts from random init."),
        _code("""
import os, sys, time, subprocess, json, glob, shutil
from pathlib import Path

os.chdir('/kaggle/working')
hits = glob.glob('/kaggle/input/**/electron/train.py', recursive=True)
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
        _md("## Step 1 — dependencies\n`datasets` for streaming the public text sources."),
        _code("""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'datasets', 'huggingface_hub'], check=False)
import datasets
print('datasets', datasets.__version__)
"""),
        _md("## Step 2 — mixed corpus + 32k tokenizer\n70% FineWeb-Edu, 15% Python-Edu, 10% TinyStories, 5% Cosmopedia-v2. "
            "Streams documents and writes uint16 token files (never stores the raw text)."),
        _code(f"""
{corpus_src}
print(Path('data100m/stats.json').read_text()[:2500] if Path('data100m/stats.json').exists() else 'NO STATS')
"""),
        _md("## Step 3 — train the 100M model\nResumable loop; the validation byte count enables tokenizer-independent bits-per-byte."),
        _code(f"""
{resume}
cfg = json.loads(Path(f'{{PROJ}}/configs/electron-100m.json').read_text())
stats = json.loads(Path('data100m/stats.json').read_text())
cfg['train'].update({{
    'data': 'data100m/train.bin',
    'val_data': 'data100m/val.bin',
    'tokenizer': 'data100m/tokenizer.json',
    'val_bytes': stats['val_bytes'],
}})
Path('config_kaggle_100m.json').write_text(json.dumps(cfg, indent=2))

env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PJRT_DEVICE='TPU')
r = subprocess.run([sys.executable, '-m', 'electron.train',
                    '--config', 'config_kaggle_100m.json',
                    '--out', 'runs/electron-100m',
                    '--resume',
                    '--max-hours', '{max_hours}'], env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Step 4 — metrics & samples"),
        _code("""
for name in ('metrics.csv', 'samples.txt', 'final_samples.txt'):
    p = Path('runs/electron-100m') / name
    if p.exists():
        print(f'===== {name} =====')
        print(p.read_text()[-4000:])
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
    (out / "train100m_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
    sources = [f"{USERNAME}/electron-code"]
    for ds in (corpus_dataset, ckpt_dataset):
        if ds:
            sources.append(ds)
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-train-100m",
        "title": "Electron Train 100M",
        "code_file": "train100m_kaggle.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": sources,
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] 100M kernel ready: {out}")


def build_tpu_smoke_kernel() -> None:
    """Diagnostic-only TPU check. Answers one question definitively:
    does `xr.device_type()` report real TPU silicon on this accelerator?
    """
    out = KAGGLE / "tpu_smoke"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron TPU diagnostic\n\n"
            "One question only: does torch_xla report `device_type() == 'TPU'` on this VM? "),
        _code("""
import os, sys, subprocess
os.environ.setdefault('PJRT_DEVICE', 'TPU')
print('python:', sys.version)
import importlib.metadata as _md
print('image torch:', _md.version('torch'))
# Install BEFORE importing torch: pip replaces the image torch on disk, but an
# already-loaded torch 2.11 stays in memory and torch_xla 2.9 then fails with
# 'undefined symbol' on import. Import order is everything here.
_u = subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'tensorflow'], capture_output=True, text=True)
print('uninstall tensorflow ->', _u.returncode)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.9.0', 'torch_xla==2.9.0', 'libtpu==0.0.21.1'],
                   capture_output=True, text=True)
import torch
print('torch after install:', torch.__version__)
print('pip torch_xla+libtpu ->', r.returncode)
if r.returncode:
    print((r.stderr or r.stdout)[-800:])
import torch_xla
print('installed torch_xla:', torch_xla.__version__, flush=True)
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
print('calling xla_device()...', flush=True)
dev = xm.xla_device()
print('got device:', dev, flush=True)
print('device_type:', xr.device_type(), flush=True)
print('world_size:', xm.world_size(), flush=True)
print('VERDICT:', 'REAL TPU' if xr.device_type() == 'TPU' else 'CPU FALLBACK', flush=True)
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
    (out / "tpu_smoke.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-tpu-smoke",
        "title": "Electron TPU Smoke",
        "code_file": "tpu_smoke.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "machine_shape": "TpuV5E8",
    }, indent=2))
    print(f"[kaggle] TPU diagnostic kernel ready: {out}")

def build_tpu_docker_kernel(image: str) -> None:
    """One-shot diagnostic: run tiny torch_xla check inside a prebuilt Docker image."""
    out = KAGGLE / "tpu_docker"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron TPU Docker diagnostic\n\n"
            f"Image: `{image}`\n\n"
            "No pip installs. Answers one question: does this image expose a real TPU "
            "(`device_type() == 'TPU'`) on Kaggle's TpuV5E8 accelerator?"),
        _code("""
import os, sys, subprocess
os.environ.setdefault('PJRT_DEVICE', 'TPU')
print('python:', sys.version)
import importlib.metadata as _md
_tver = _md.version('torch')
print('image torch (Kaggle default image, docker_image ignored):', _tver)
# Installs ONLY torch_xla + a cp313-capable libtpu; never downgrade torch.
_u = subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'tensorflow'], capture_output=True, text=True)
print('uninstall tensorflow ->', _u.returncode)
_lib = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', 'libtpu==0.0.21.1'],
                      capture_output=True, text=True)
print('pip libtpu ->', _lib.returncode)
_x = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'torch_xla==2.9.0'],
                    capture_output=True, text=True)
print('pip torch_xla ->', _x.returncode)
if _x.returncode:
    print((_x.stderr or _x.stdout)[-800:])
import torch
print('torch after install:', torch.__version__, flush=True)
import torch_xla
print('torch_xla:', torch_xla.__version__, flush=True)
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
print('calling xla_device()...', flush=True)
dev = xm.xla_device()
print('got device:', dev, flush=True)
print('device_type:', xr.device_type(), flush=True)
print('world_size:', xm.world_size(), flush=True)
print('VERDICT:', 'REAL TPU' if xr.device_type() == 'TPU' else 'CPU FALLBACK', flush=True)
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
    (out / "tpu_docker.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-tpu-docker",
        "title": "Electron TPU Docker",
        "code_file": "tpu_docker.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "machine_shape": "TpuV5E8",
        "docker_image": image,
    }, indent=2))
    print(f"[kaggle] TPU Docker diagnostic kernel ready: {out} (image={image})")


def build_worker_kernel(username: str, device: str, worker_id: str,
                        dataset: str | None = None, steps: int = 50,
                        batch_size: int = 4, seq_len: int = 128,
                        corpus_dataset: str | None = None,
                        shard_index: int = 0, num_shards: int = 1,
                        inner_lr: float = 3e-4) -> None:
    """One DiLoCo worker kernel for a given account + device (tpu/gpu).

    Clones the public GitHub repo (no cross-account code dataset needed), mounts
    that account's round dataset, trains H steps and writes a delta.
    """
    assert device in ("tpu", "gpu")
    dataset = dataset or f"{username}/electron-round0"
    out = KAGGLE / f"worker_{username}_{device}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    if device == "tpu":
        device_cell = """
import subprocess, sys
def _pip(*pkgs):
    cmd = [sys.executable, '-m', 'pip', 'uninstall', '-y', *pkgs[1:]] if pkgs and pkgs[0] == 'uninstall' else [sys.executable, '-m', 'pip', 'install', '-q', *pkgs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print('pip', ' '.join(pkgs), '->', r.returncode)
    if r.returncode: print((r.stderr or r.stdout)[-800:])
# Install the matching pair together. Do NOT downgrade torch alone:
# torch_xla ships no wheel for Kaggle's newer torch, and a lone downgrade
# breaks the _XLAC ABI and hangs device initialisation.
_pip('uninstall', '-y', 'tensorflow')
_pip('--no-deps', 'libtpu==0.0.21.1')
_pip('torch==2.9.0', 'torch_xla==2.9.0')
import os
os.environ['PJRT_DEVICE'] = 'TPU'
import torch, torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
dev = xm.xla_device()
print('PJRT device type:', xr.device_type())
assert xr.device_type() == 'TPU', 'PJRT backend is not TPU (silent CPU fallback)'
DEVICE = 'xla'
print('torch', torch.__version__, 'torch_xla', torch_xla.__version__, 'device', dev)
"""
    else:
        device_cell = """
import torch
assert torch.cuda.is_available(), 'GPU kernel requested but no CUDA device'
DEVICE = 'cuda'
print('torch', torch.__version__, 'gpu', torch.cuda.get_device_name(0))
"""

    cells = [
        _md(f"# Electron DiLoCo worker `{worker_id}` ({device})\n\n"
            f"Account `{username}` · round dataset `{dataset}` · 50 inner steps."),
        _code("""
import os, sys, glob, json, subprocess, shutil
from pathlib import Path

os.chdir('/kaggle/working')
if not Path('electron').exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/uchitchakma/electron', 'electron'], check=True)
PROJ = '/kaggle/working/electron'
sys.path.insert(0, PROJ)
print('PROJ =', PROJ)
"""),
        _md("## Device"),
        _code(device_cell),
        _md("## Round + worker"),
        _code(f"""
src = Path(glob.glob('/kaggle/input/**/global.pt', recursive=True)[0]).parent
print('round source:', src)
work = Path('work'); work.mkdir(exist_ok=True)
for f in ('train.bin', 'val.bin'):
    hits = glob.glob(f'/kaggle/input/**/{{f}}', recursive=True)
    assert hits, f'{{f}} not mounted'
    shutil.copy(hits[0], work / f)
(work / 'round_000').mkdir(exist_ok=True)
for f in ('global.pt', 'meta.json'):
    shutil.copy(src / f, work / 'round_000' / f)

from electron.diloco import worker_train
info = worker_train('work/round_000', 'work/train.bin', 'work/round_000',
                    worker_id='{worker_id}', steps={steps}, batch_size={batch_size},
                    seq_len={seq_len}, lr={inner_lr}, device=DEVICE, seed=0,
                    shard_index={shard_index}, num_shards={num_shards})
print('WORKER INFO', json.dumps(info))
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
    (out / f"worker_{device}.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/electron-{device}-worker",
        "title": f"Electron {device.upper()} Worker",
        "code_file": f"worker_{device}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": device == "gpu",
        "enable_tpu": device == "tpu",
        "enable_internet": True,
        "dataset_sources": [dataset] + ([corpus_dataset] if corpus_dataset else []),
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] worker kernel ready: {out} ({username}/{device})")


def build_tpu_train_kernel(max_hours: float = 8.0) -> None:
    """Overnight TPU continuation of the 100M model from the latest checkpoint."""
    out = KAGGLE / "tpu_train"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron-100M on TPU\n\n"
            "Resumes the 100M model from `electron-ckpt` on the Kaggle TPU pool "
            "(torch_xla), training for up to 8 hours with checkpoints every 500 steps."),
        _code("""
import os, sys, glob, json, subprocess, shutil
from pathlib import Path

os.chdir('/kaggle/working')
hits = glob.glob('/kaggle/input/**/electron/train.py', recursive=True)
assert hits, 'electron code dataset not mounted'
PROJ = str(Path(hits[0]).parent.parent)
sys.path.insert(0, PROJ)
print('PROJ =', PROJ)
"""),
        _md("## XLA environment\nKaggle's image pairs torch 2.11 with an incompatible torch_xla; pin a matching pair."),
        _code("""
def _pip(*pkgs):
    cmd = [sys.executable, '-m', 'pip', 'uninstall', '-y', *pkgs[1:]] if pkgs and pkgs[0] == 'uninstall' else [sys.executable, '-m', 'pip', 'install', '-q', *pkgs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print('pip', ' '.join(pkgs), '->', r.returncode)
    if r.returncode:
        print((r.stderr or r.stdout)[-800:])
_pip('uninstall', '-y', 'tensorflow')
_pip('--no-deps', 'libtpu==0.0.21.1')
_pip('torch==2.9.0', 'torch_xla==2.9.0')

import os
os.environ['PJRT_DEVICE'] = 'TPU'
import torch, torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
dev = xm.xla_device()
print('PJRT device type:', xr.device_type())
assert xr.device_type() == 'TPU', 'PJRT backend is not TPU (silent CPU fallback)'
print('torch', torch.__version__, 'torch_xla', torch_xla.__version__, 'device', dev)
"""),
        _md("## Resume data + checkpoint"),
        _code("""
work = Path('data100m'); work.mkdir(exist_ok=True)
for f in ('train.bin', 'val.bin', 'tokenizer.json', 'stats.json'):
    hits = glob.glob(f'/kaggle/input/**/{f}', recursive=True)
    assert hits, f'{f} not mounted'
    shutil.copy(hits[0], work / f)
ckpts = glob.glob('/kaggle/input/**/latest.pt', recursive=True)
assert ckpts, 'checkpoint dataset not mounted'
Path('runs/electron-100m').mkdir(parents=True, exist_ok=True)
shutil.copy(ckpts[0], 'runs/electron-100m/latest.pt')
print('corpus + checkpoint ready:', ckpts[0])
"""),
        _md("## Train"),
        _code(f"""
cfg = json.loads(Path(f'{{PROJ}}/configs/electron-100m.json').read_text())
stats = json.loads(Path('data100m/stats.json').read_text())
cfg['train'].update({{
    'data': 'data100m/train.bin',
    'val_data': 'data100m/val.bin',
    'tokenizer': 'data100m/tokenizer.json',
    'val_bytes': stats['val_bytes'],
    'sample_interval': 999999,   # skip sampling during the TPU run (multinomial is slow on XLA)
}})
Path('config_tpu_100m.json').write_text(json.dumps(cfg, indent=2))

env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PJRT_DEVICE='TPU')
r = subprocess.run([sys.executable, '-m', 'electron.train',
                    '--config', 'config_tpu_100m.json',
                    '--out', 'runs/electron-100m',
                    '--resume', '--max-hours', '{max_hours}'], env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Metrics"),
        _code("""
p = Path('runs/electron-100m/metrics.csv')
print(p.read_text()[-3000:] if p.exists() else 'NO METRICS')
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
    (out / "tpu_train.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USERNAME}/electron-tpu-train",
        "title": "Electron TPU Train",
        "code_file": "tpu_train.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{USERNAME}/electron-code", f"{USERNAME}/electron-corpus",
                            f"{USERNAME}/electron-ckpt"],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] TPU training kernel ready: {out}")


def build_code_branch_kernel(username: str | None = None,
                             corpus_dataset: str | None = None,
                             ckpt_dataset: str | None = None,
                             target_tokens: int = 250_000_000,
                             max_hours: float = 8.0,
                             branch_name: str = "electron-code-math-branch") -> Path:
    """Code+math branch: resume the 100M model on a new corpus with the same tokenizer/val.

    Writes a self-contained Kaggle notebook that clones the repo, builds a code+math
    train shard with the base 32k tokenizer, and continues training from the base
    checkpoint to max_steps (1B tokens) while evaluating on the base validation set.
    """
    username = username or USERNAME
    corpus_dataset = corpus_dataset or f"{username}/electron-corpus"
    ckpt_dataset = ckpt_dataset or f"{username}/electron-ckpt"
    out = KAGGLE / f"code_branch_{username}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md(f"# Electron-100M code+math branch (`{username}`)\n\n"
            "Continues from the 876.8M-token checkpoint on a disjoint code+math corpus "
            "(codeparrot-clean + open-web-math + finemath-4plus + fineweb-edu + cosmopedia-v2), "
            "using the base 32k tokenizer and base validation set for direct comparison "
            "with the main 1B run."),
        _code("""
import os, sys, time, subprocess, json, glob, shutil
from pathlib import Path

os.chdir('/kaggle/working')
if not Path('electron').exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/uchitchakma/electron', 'electron'], check=True)
PROJ = '/kaggle/working/electron'
sys.path.insert(0, PROJ)
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _md("## Dependencies\n`datasets` streams the public code/math sources."),
        _code("""
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                'datasets', 'huggingface_hub'], check=False)
import datasets
print('datasets', datasets.__version__)
"""),
        _md("## Base tokenizer, validation set and checkpoint"),
        _code("""
base = Path('data_base'); base.mkdir(exist_ok=True)
tok_hits = glob.glob('/kaggle/input/**/tokenizer.json', recursive=True)
val_hits = glob.glob('/kaggle/input/**/val.bin', recursive=True)
stats_hits = glob.glob('/kaggle/input/**/stats.json', recursive=True)
assert tok_hits and val_hits and stats_hits, 'base corpus dataset not mounted'
shutil.copy(tok_hits[0], base / 'tokenizer.json')
shutil.copy(val_hits[0], base / 'val.bin')
shutil.copy(stats_hits[0], base / 'stats.json')
base_stats = json.loads((base / 'stats.json').read_text())
print('base tokenizer:', tok_hits[0])
print('base stats:', base_stats)

ckpts = glob.glob('/kaggle/input/**/latest.pt', recursive=True)
assert ckpts, 'checkpoint dataset not mounted'
Path('runs/electron-code-branch').mkdir(parents=True, exist_ok=True)
shutil.copy(ckpts[0], 'runs/electron-code-branch/latest.pt')
print('resuming from', ckpts[0])
"""),
        _md("## Build the code+math train corpus\nSame 32k tokenizer; streams code and math into uint16 tokens."),
        _code(f"""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
t0 = time.time()
r = subprocess.run([sys.executable, f'{{PROJ}}/scripts/build_corpus.py',
                    '--out', 'data_branch',
                    '--target-tokens', '{target_tokens}',
                    '--val-tokens', '5000000',
                    '--mix', 'code-math',
                    '--tokenizer', 'data_base/tokenizer.json'], env=env, timeout=1800)
print('corpus exit code:', r.returncode, f'({{time.time()-t0:.1f}}s)')
assert r.returncode == 0, 'code+math corpus build failed'
print(Path('data_branch/stats.json').read_text()[:2500])
"""),
        _md("## Train the branch\nResumes at step 13,379 (876.8M tokens) and runs to the config's 15,259 steps (1B tokens)."),
        _code(f"""
cfg = json.loads(Path(f'{{PROJ}}/configs/electron-100m.json').read_text())
base_stats = json.loads(Path('data_base/stats.json').read_text())
branch_stats = json.loads(Path('data_branch/stats.json').read_text())
assert branch_stats['train_tokens'] >= 130_000_000, branch_stats['train_tokens']
cfg['train'].update({{
    'data': 'data_branch/train.bin',
    'val_data': 'data_base/val.bin',
    'tokenizer': 'data_base/tokenizer.json',
    'val_bytes': int(base_stats['val_bytes']),
}})
Path('config_code_branch.json').write_text(json.dumps(cfg, indent=2))
meta = {{
    'branch': '{branch_name}',
    'mix': 'code-math',
    'branch_train_tokens': branch_stats['train_tokens'],
    'base_ckpt': ckpts[0],
    'base_val_bytes': int(base_stats['val_bytes']),
}}
Path('branch_meta.json').write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))

env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
r = subprocess.run([sys.executable, '-m', 'electron.train',
                    '--config', 'config_code_branch.json',
                    '--out', 'runs/electron-code-branch',
                    '--resume',
                    '--max-hours', '{max_hours}'], env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Metrics and artifacts"),
        _code("""
for name in ('metrics.csv', 'samples.txt', 'final_samples.txt'):
    p = Path('runs/electron-code-branch') / name
    if p.exists():
        print(f'===== {name} =====')
        print(p.read_text()[-4000:])
print('output files:', sorted(str(p) for p in Path('runs/electron-code-branch').glob('*')))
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
    (out / "code_branch.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{branch_name}",
        "title": "Electron Code Math Branch",
        "code_file": "code_branch.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [corpus_dataset, ckpt_dataset],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] code branch kernel ready: {out} ({username}/{branch_name})")
    return out


def build_ddp_smoke_kernel(username: str | None = None,
                           branch_name: str = "electron-ddp-smoke") -> Path:
    """2xT4 DDP smoke test: 1-GPU vs 2-GPU throughput on the 100M config (synthetic tokens)."""
    username = username or USERNAME
    out = KAGGLE / f"ddp_smoke_{username}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md("# Electron 2xT4 DDP smoke test\n\n"
            "Checks whether `torch.distributed.run` + NCCL + DDP works across both "
            "Kaggle T4 GPUs and measures tokens/sec for 1 GPU vs 2 GPUs on the 100M config. "
            "Uses synthetic tokens (no dataset mounted)."),
        _code("""
import os, sys, subprocess
from pathlib import Path

os.chdir('/kaggle/working')
if not Path('electron').exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/uchitchakma/electron', 'electron'], check=True)
PROJ = '/kaggle/working/electron'
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _md("## Run 1 GPU then 2 GPU DDP\nSame global tokens/step (batch 8 x accum 8 x seq 1024 = 65,536 tokens/step)."),
        _code("""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
for tag, nproc in (('single', 1), ('ddp', 2)):
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
           f'--nproc_per_node={nproc}', 'scripts/ddp_smoke.py', '--tag', tag]
    print('RUN', ' '.join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=PROJ, env=env)
    print('EXIT', tag, r.returncode, flush=True)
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
    (out / "ddp_smoke.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{branch_name}",
        "title": "Electron DDP Smoke",
        "code_file": "ddp_smoke.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] DDP smoke kernel ready: {out} ({username}/{branch_name})")
    return out


def build_ddp_train_kernel(username: str | None = None,
                           corpus_dataset: str | None = None,
                           ckpt_dataset: str | None = None,
                           branch_name: str = "electron-ddp-train",
                           max_hours: float = 7.5,
                           extra_tokens: int = 1_000_000_000) -> Path:
    """Overnight 2xT4 DDP continuation from the 1B checkpoint on the base corpus.

    Keeps the global batch at 65,536 tokens/step (batch 8 x accum 4 per GPU x 2
    ranks), warm-restarts the cosine at lr 1.2e-4 with no warmup, and decays to
    25% of it over the next 1B tokens.
    """
    username = username or USERNAME
    corpus_dataset = corpus_dataset or f"{username}/electron-corpus"
    ckpt_dataset = ckpt_dataset or f"{username}/electron-ckpt"
    max_steps = 15259 + extra_tokens // 65536
    out = KAGGLE / f"ddp_train_{username}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md(f"# Electron-100M overnight DDP continuation (`{username}`)\n\n"
            "Resumes the 1B-token base checkpoint and keeps training on the base corpus "
            "with 2x T4 under DistributedDataParallel. Global batch is unchanged "
            "(65,536 tokens/step), so the effective optimization stays comparable."),
        _code("""
import os, sys, subprocess
from pathlib import Path

os.chdir('/kaggle/working')
if not Path('electron').exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/uchitchakma/electron', 'electron'], check=True)
PROJ = '/kaggle/working/electron'
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _md("## Data and checkpoint\nOne corpus for both ranks (each rank reads a disjoint shard), one shared checkpoint."),
        _code(f"""
import glob, json, shutil
from pathlib import Path

tok = glob.glob('/kaggle/input/**/tokenizer.json', recursive=True)[0]
train = glob.glob('/kaggle/input/**/train.bin', recursive=True)[0]
val = glob.glob('/kaggle/input/**/val.bin', recursive=True)[0]
stats = glob.glob('/kaggle/input/**/stats.json', recursive=True)[0]
ckpt = glob.glob('/kaggle/input/**/latest.pt', recursive=True)[0]
print('tokenizer', tok); print('train', train); print('val', val); print('ckpt', ckpt)

cfg = json.loads(Path(f'{{PROJ}}/configs/electron-100m.json').read_text())
st = json.loads(Path(stats).read_text())
cfg['train'].update({{
    'data': train, 'val_data': val, 'tokenizer': tok,
    'val_bytes': int(st['val_bytes']),
    'grad_accum': 4,          # 8 x 4 x 1024 x 2 ranks = 65,536 tokens/step
    'warmup_steps': 0,
    'lr': 1.2e-4,
    'min_lr_ratio': 0.25,
    'max_steps': {max_steps},
}})
Path('config_ddp.json').write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg['train'], indent=2)[:1200])

Path('runs/electron-100m-ddp').mkdir(parents=True, exist_ok=True)
shutil.copy(ckpt, 'runs/electron-100m-ddp/latest.pt')
print('seeded resume checkpoint from', ckpt)
"""),
        _md("## Train with 2 GPUs (DDP)\nStops gracefully after the time limit and checkpoints every 500 steps."),
        _code(f"""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
       '--module', 'electron.train', '--config', 'config_ddp.json',
       '--out', 'runs/electron-100m-ddp', '--resume', '--max-hours', '{max_hours}']
print('RUN', ' '.join(cmd), flush=True)
r = subprocess.run(cmd, env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Metrics"),
        _code("""
from pathlib import Path
p = Path('runs/electron-100m-ddp/metrics.csv')
if p.exists():
    print(p.read_text()[-4000:])
print('output files:', sorted(str(x) for x in Path('runs/electron-100m-ddp').glob('*')))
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
    (out / "ddp_train.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{branch_name}",
        "title": "Electron DDP Train",
        "code_file": "ddp_train.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [corpus_dataset, ckpt_dataset],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] DDP train kernel ready: {out} ({username}/{branch_name})")
    return out


def build_sft_kernel(username: str | None = None,
                     corpus_dataset: str | None = None,
                     ckpt_kernel: str | None = "chakmauchit/electron-ddp-train",
                     branch_name: str = "electron-sft-chat",
                     max_steps: int = 600,
                     max_hours: float = 2.0) -> Path:
    """SFT chat baseline: dolly-15k with assistant-only loss, from the current base checkpoint.

    The base checkpoint is mounted from a completed training kernel's output
    (kernel_sources) rather than a dataset version, which was unreliable.
    """
    username = username or USERNAME
    corpus_dataset = corpus_dataset or f"{username}/electron-corpus"
    ckpt_kernel = ckpt_kernel or "chakmauchit/electron-ddp-train"
    out = KAGGLE / f"sft_{username}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md(f"# Electron-100M SFT chat baseline (`{username}`)\n\n"
            "Fine-tunes the current base checkpoint on dolly-15k with assistant-only loss "
            "(the template uses the tokenizer's existing `<|user|>` / `<|assistant|>` / `<|end|>` tokens)."),
        _code("""
import os, sys, subprocess
from pathlib import Path

os.chdir('/kaggle/working')
if not Path('electron').exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/uchitchakma/electron', 'electron'], check=True)
PROJ = '/kaggle/working/electron'
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
"""),
        _md("## Dependencies"),
        _code("""
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U',
                'datasets', 'huggingface_hub'], check=False)
import datasets
print('datasets', datasets.__version__)
"""),
        _md("## Build the SFT data (dolly-15k, assistant-only mask)"),
        _code("""
import glob, shutil
from pathlib import Path

tok = glob.glob('/kaggle/input/**/tokenizer.json', recursive=True)[0]
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1')
r = subprocess.run([sys.executable, f'{PROJ}/scripts/build_sft.py',
                    '--out', 'data_sft', '--tokenizer', tok,
                    '--val-examples', '300'], env=env)
print('sft data exit code:', r.returncode)
assert r.returncode == 0
print(Path('data_sft/stats.json').read_text())
"""),
        _md("## Seed the checkpoint and config"),
        _code(f"""
import json
from pathlib import Path
import torch

ckpt = glob.glob('/kaggle/input/**/latest.pt', recursive=True)[0]
Path('runs/electron-sft-chat').mkdir(parents=True, exist_ok=True)
shutil.copy(ckpt, 'runs/electron-sft-chat/latest.pt')
print('seeded from', ckpt)

cfg = json.loads(Path(f'{{PROJ}}/configs/electron-100m.json').read_text())
cfg['train'].update({{
    'data': 'data_sft/train.bin', 'mask_data': 'data_sft/train_mask.bin',
    'val_data': 'data_sft/val.bin', 'val_mask_data': 'data_sft/val_mask.bin',
    'tokenizer': 'data_sft/tokenizer.json',
    'seq_len': 512, 'batch_size': 8, 'grad_accum': 4,
    'lr': 1e-4, 'min_lr_ratio': 0.1, 'warmup_steps': 50,
    'max_steps': {max_steps}, 'eval_interval': 100, 'ckpt_interval': 100,
    'log_interval': 20, 'sample_interval': 100000,
}})
Path('config_sft.json').write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg['train'], indent=2))
"""),
        _md("## Train"),
        _code(f"""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
r = subprocess.run([sys.executable, '-m', 'electron.train',
                    '--config', 'config_sft.json', '--out', 'runs/electron-sft-chat',
                    '--resume', '--reset-step', '--max-hours', '{max_hours}'], env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Chat samples from the SFT checkpoint"),
        _code("""
import sys, torch
sys.path.insert(0, PROJ)
from electron.generate import load_model
from electron.tokenizer import BPETokenizer
model, ck = load_model('runs/electron-sft-chat/best.pt', torch.device('cuda'))
tok = BPETokenizer.load('data_sft/tokenizer.json')
end = tok.special_ids['<|end|>']
for q in ['What is a variable in Python?', 'Write a short poem about the sea.', 'Hi! How are you?']:
    prompt = f'<|user|>{q}<|end|><|assistant|>'
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device='cuda')
    out = model.generate(ids, max_new_tokens=120, temperature=0.8, top_k=50, top_p=0.95, stop_ids={end})
    reply = tok.decode(out[0].tolist()[len(ids[0]):]).replace('<|end|>', '')
    print('Q:', q)
    print(reply.strip())
    print('---')
"""),
        _md("## Metrics"),
        _code("""
from pathlib import Path
p = Path('runs/electron-sft-chat/metrics.csv')
if p.exists():
    print(p.read_text()[-3000:])
print('output files:', sorted(str(x) for x in Path('runs/electron-sft-chat').glob('*')))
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
    (out / "sft_chat.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{branch_name}",
        "title": "Electron SFT Chat",
        "code_file": "sft_chat.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [corpus_dataset],
        "competition_sources": [],
        "kernel_sources": [ckpt_kernel],
    }, indent=2))
    print(f"[kaggle] SFT kernel ready: {out} ({username}/{branch_name})")
    return out


def build_300m_kernel(username: str | None = None,
                      corpus_dataset: str | None = None,
                      ckpt_dataset: str | None = None,
                      branch_name: str = "electron-train-300m",
                      smoke_steps: int = 50,
                      max_hours: float = 7.5,
                      compile_model: bool = False,
                      expected_step: int | None = None) -> Path:
    """300M rung: 50-step VRAM/throughput smoke, then a resumable multi-session run.

    Uses the verified 3B-token `general-code` corpus and 2xT4 DDP (65,536
    tokens/step). Stop at `max_hours`, then relaunch with `--resume` for the next
    session: the whole run is 45,776 steps (~3B tokens).
    """
    username = username or USERNAME
    corpus_dataset = corpus_dataset or f"{username}/electron-corpus-300m"
    out = KAGGLE / f"train_300m_{username}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    cells = [
        _md(f"# Electron-300M (`{username}`)\n\n"
            "Smoke first (50 steps: VRAM and throughput), then the multi-session run on "
            "the verified 3B-token general+code corpus with 2xT4 DDP."),
        _code("""
import os, sys, subprocess
from pathlib import Path

os.chdir('/kaggle/working')
if not Path('electron').exists():
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/uchitchakma/electron', 'electron'], check=True)
PROJ = '/kaggle/working/electron'
print('PROJ =', PROJ)

import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'GPU {i}: {p.name}, {p.total_memory/1e9:.1f} GB')
"""),
        _md("## Data (verified 3B-token corpus)"),
        _code("""
import glob, json
from pathlib import Path

tok = glob.glob('/kaggle/input/**/tokenizer.json', recursive=True)[0]
train = glob.glob('/kaggle/input/**/train.bin', recursive=True)[0]
val = glob.glob('/kaggle/input/**/val.bin', recursive=True)[0]
stats = glob.glob('/kaggle/input/**/stats.json', recursive=True)[0]
st = json.loads(Path(stats).read_text())
print('train', train, Path(train).stat().st_size/1e9, 'GB')
print('val', val)
print('train tokens', st['train_tokens'], 'val tokens', st['val_tokens'], 'val_bytes', st['val_bytes'])
for k, v in st['sources'].items():
    print(f"  {k:55s} {v['tokens']/1e6:9.1f}M  {100*v['tokens']/st['train_tokens']:5.1f}%")
assert any('codeparrot' in k and v['tokens'] > 0 for k, v in st['sources'].items()), 'no code data'

cfg = json.loads(Path(f'{PROJ}/configs/electron-300m.json').read_text())
cfg['train'].update({'data': train, 'val_data': val, 'tokenizer': tok, 'val_bytes': int(st['val_bytes'])})
Path('config_300m.json').write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg['train'], indent=2))
"""),
        _md(f"## Smoke: {smoke_steps} steps\nConfirms the 300M fits a T4 and measures tok/s before committing a session."),
        _code(f"""
env = dict(os.environ, PYTHONPATH=PROJ, PYTHONUNBUFFERED='1',
           PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
smoke = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
         '--module', 'electron.train', '--config', 'config_300m.json',
         '--out', 'runs/electron-300m-smoke', '--max-steps', '{smoke_steps}', '--max-hours', '0.2']
print('SMOKE', ' '.join(smoke), flush=True)
r = subprocess.run(smoke, env=env)
print('smoke exit code:', r.returncode)
assert r.returncode == 0, 'smoke failed: fix VRAM/config before the long run'
"""),
        _md("## Multi-session run\nStops at the time limit and checkpoints every 500 steps. If a checkpoint dataset is mounted it resumes from it, so progress survives across sessions."),
        _code(f"""
import glob, shutil
from pathlib import Path

Path('runs/electron-300m').mkdir(parents=True, exist_ok=True)
resume_args = []
seeded = glob.glob('/kaggle/input/**/latest.pt', recursive=True)
if seeded:
    shutil.copy(seeded[0], 'runs/electron-300m/latest.pt')
    resume_args = ['--resume']
    print('resuming from', seeded[0])
    if {expected_step!r} is not None:
        ck = torch.load('runs/electron-300m/latest.pt', map_location='cpu', weights_only=False)
        assert ck['step'] == {expected_step!r}, (
            f"stale checkpoint mounted: step {{ck['step']}} != expected {{expected_step!r}}")
        print('checkpoint step verified:', ck['step'])
else:
    print('no checkpoint mounted: starting from step 0')

cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
       '--module', 'electron.train', '--config', 'config_300m.json',
       '--out', 'runs/electron-300m', '--max-hours', '{max_hours}'] + resume_args
if {compile_model!r}:
    cmd.append('--compile')
print('RUN', ' '.join(cmd), flush=True)
r = subprocess.run(cmd, env=env)
print('training exit code:', r.returncode)
"""),
        _md("## Metrics"),
        _code("""
from pathlib import Path
for run in ('runs/electron-300m-smoke', 'runs/electron-300m'):
    p = Path(run) / 'metrics.csv'
    print('=====', run, '=====')
    print(p.read_text()[-3000:] if p.exists() else '(no metrics)')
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
    (out / "train_300m.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{branch_name}",
        "title": "Electron Train 300M",
        "code_file": "train_300m.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ([corpus_dataset] + ([ckpt_dataset] if ckpt_dataset else [])),
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=2))
    print(f"[kaggle] 300M kernel ready: {out} ({username}/{branch_name})")
    return out


if __name__ == "__main__":
    build_dataset()
    build_kernel()
    build_kernel_100m()
    build_tpu_smoke_kernel()
    build_tpu_train_kernel()
