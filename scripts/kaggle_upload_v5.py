#!/usr/bin/env python3
"""Upload Electron-300M overtrain-v5 checkpoints to Kaggle via kagglehub + KGAT token."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--handle", default="chakmauchit/electron-ckpt-300m-overtrain-v5")
    ap.add_argument("--run-dir", default="runs/electron-300m-overtrain-v5")
    ap.add_argument("--data-dir", default="data_overtrain_300m_v5")
    ap.add_argument("--notes", default="overtrain-v5 checkpoint")
    args = ap.parse_args()

    tok_file = Path.home() / ".kaggle" / "access_token"
    if tok_file.exists() and not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = tok_file.read_text(encoding="utf-8").strip()

    import kagglehub

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    stage = Path(".kaggle_stage_upload")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    copied = []
    for src in [
        run_dir / "best.pt",
        run_dir / "latest.pt",
        run_dir / "metrics.csv",
        run_dir / "config.json",
        data_dir / "tokenizer.json",
        data_dir / "stats.json",
    ]:
        if src.exists():
            dst = stage / src.name
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            copied.append(src.name)

    if not copied:
        print("[kaggle-upload] nothing to upload yet", flush=True)
        shutil.rmtree(stage, ignore_errors=True)
        return

    print(f"[kaggle-upload] uploading {copied} -> {args.handle}", flush=True)
    kagglehub.dataset_upload(args.handle, str(stage), version_notes=args.notes)
    shutil.rmtree(stage, ignore_errors=True)
    print(f"[kaggle-upload] DONE -> {args.handle}", flush=True)


if __name__ == "__main__":
    main()
