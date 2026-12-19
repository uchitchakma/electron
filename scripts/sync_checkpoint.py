"""Move Electron checkpoints between Kaggle accounts/sessions.

Rotation workflow (when one account's weekly quota is spent):

  1. Session on account A ends -> download its latest.pt:
       python scripts/sync_checkpoint.py download \
           --kernel <accountA>/electron-train-100m --dest ckpt
  2. Switch the active Kaggle credentials to account B.
  3. Publish the checkpoint as B's dataset version:
       python scripts/sync_checkpoint.py upload \
           --ckpt ckpt/runs/electron-100m/latest.pt \
           --dataset <accountB>/electron-ckpt
  4. Push the training kernel under B (it mounts B's dataset) and resume.

All Kaggle calls inherit the active credentials (~/.kaggle/kaggle.json or
KAGGLE_USERNAME/KAGGLE_KEY), so this script never stores any account secrets.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def find_latest(run_dir: str | Path) -> Path:
    """Return latest.pt (or the newest .pt) in a run directory."""
    run_dir = Path(run_dir)
    candidate = run_dir / "latest.pt"
    if candidate.exists():
        return candidate
    pts = sorted(run_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not pts:
        raise FileNotFoundError(f"no checkpoint (*.pt) found in {run_dir}; did the kernel finish?")
    return pts[-1]


def _kaggle(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "kaggle", *args], check=True)


def parse_dataset_files_listing(text: str, filename: str = "latest.pt") -> int | None:
    """Size of `filename` from `kaggle datasets files` table output."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == filename:
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def wait_for_remote_size(dataset: str, expected: int, attempts: int = 20,
                        delay: float = 30.0) -> int:
    """Wait until the dataset reports `expected` bytes (versions settle asynchronously)."""
    size = None
    for i in range(attempts):
        try:
            out = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "files", dataset],
                                 capture_output=True, text=True, check=True).stdout
        except subprocess.CalledProcessError:
            # A version still finalizing answers 403; keep waiting.
            out = ""
        size = parse_dataset_files_listing(out)
        if size == expected:
            print(f"[sync] verified {dataset}/latest.pt = {expected} bytes")
            return size
        if i < attempts - 1:
            time.sleep(delay)
    raise SystemExit(f"[sync] upload verification failed for {dataset}: "
                     f"remote {size} != local {expected} bytes")


def download(kernel: str, dest: str | Path) -> Path:
    """Download a kernel's output and return the checkpoint inside it."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    _kaggle("kernels", "output", kernel, "-p", str(dest))
    hits = sorted(dest.rglob("latest.pt"), key=lambda p: p.stat().st_mtime)
    if not hits:
        hits = sorted(dest.rglob("*.pt"), key=lambda p: p.stat().st_mtime)
    if not hits:
        raise FileNotFoundError(f"no checkpoint in the output of {kernel} ({dest})")
    return hits[-1]


def upload(ckpt: str | Path, dataset: str, message: str = "new training checkpoint") -> None:
    """Publish a checkpoint as a new version of a Kaggle dataset (creates it if missing)."""
    ckpt = Path(ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        shutil.copy(ckpt, d / "latest.pt")
        (d / "dataset-metadata.json").write_text(json.dumps({
            "title": dataset.split("/")[-1].replace("-", " ").title(),
            "id": dataset,
            "licenses": [{"name": "CC0-1.0"}],
        }, indent=2))
        try:
            _kaggle("datasets", "version", "-p", str(d), "-m", message, "--dir-mode", "zip")
        except subprocess.CalledProcessError:
            # First upload for this account: the dataset does not exist yet.
            _kaggle("datasets", "create", "-p", str(d), "--dir-mode", "zip")
    # A truncated upload still exits 0, so verify the published size.
    wait_for_remote_size(dataset, ckpt.stat().st_size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download a kernel's checkpoint")
    d.add_argument("--kernel", required=True, help="owner/slug of the training kernel")
    d.add_argument("--dest", default="ckpt")

    u = sub.add_parser("upload", help="publish a checkpoint as a dataset version")
    u.add_argument("--ckpt", required=True)
    u.add_argument("--dataset", required=True, help="owner/electron-ckpt")
    u.add_argument("--message", default="new training checkpoint")

    f = sub.add_parser("latest", help="print the newest checkpoint in a run dir")
    f.add_argument("--run-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "download":
        print(download(args.kernel, args.dest))
    elif args.cmd == "upload":
        upload(args.ckpt, args.dataset, args.message)
    else:
        print(find_latest(args.run_dir))


if __name__ == "__main__":
    main()
