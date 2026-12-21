"""Checks for the Kaggle notebook builders (no network)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_kaggle as bk  # noqa: E402


def test_code_branch_kernel_metadata_and_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_code_branch_kernel(
        username="chakmauchit", target_tokens=123_000_000, max_hours=6.0)

    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "chakmauchit/electron-code-math-branch"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert "chakmauchit/electron-corpus" in meta["dataset_sources"]
    assert "chakmauchit/electron-ckpt" in meta["dataset_sources"]

    nb = json.loads((out / "code_branch.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "'--mix', 'code-math'" in code
    assert "'--target-tokens', '123000000'" in code
    assert "data_base/val.bin" in code
    assert "electron-code-branch" in code
    assert "'--resume'" in code


def test_ddp_smoke_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_ddp_smoke_kernel(username="deepikalobo")

    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "deepikalobo/electron-ddp-smoke"
    assert meta["enable_gpu"] is True
    assert meta["dataset_sources"] == []

    nb = json.loads((out / "ddp_smoke.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "torch.distributed.run" in code
    assert "nproc_per_node={nproc}" in code
    assert "('single', 1), ('ddp', 2)" in code
    assert "scripts/ddp_smoke.py" in code
    script = (Path(__file__).resolve().parent.parent / "scripts" / "ddp_smoke.py").read_text()
    assert "DistributedDataParallel" in script


def test_ddp_train_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_ddp_train_kernel(username="chakmauchit", extra_tokens=65536 * 10)

    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "chakmauchit/electron-ddp-train"
    assert meta["enable_gpu"] is True
    assert "chakmauchit/electron-corpus" in meta["dataset_sources"]
    assert "chakmauchit/electron-ckpt" in meta["dataset_sources"]

    nb = json.loads((out / "ddp_train.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "nproc_per_node=2" in code
    assert "'--module', 'electron.train'" in code
    assert "'--resume'" in code
    assert "'grad_accum': 4" in code
    assert "'max_steps': 15269" in code


def test_sft_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_sft_kernel(username="chakmauchit", max_steps=123)

    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "chakmauchit/electron-sft-chat"
    assert meta["enable_gpu"] is True
    assert "chakmauchit/electron-corpus" in meta["dataset_sources"]
    assert meta["kernel_sources"] == ["chakmauchit/electron-ddp-train"]

    nb = json.loads((out / "sft_chat.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "build_sft.py" in code
    assert "'mask_data': 'data_sft/train_mask.bin'" in code
    assert "'--reset-step'" in code
    assert "'max_steps': 123" in code
    assert "stop_ids={end}" in code


def test_300m_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_300m_kernel(username="chakmauchit", smoke_steps=50, max_hours=7.5)

    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "chakmauchit/electron-train-300m"
    assert meta["enable_gpu"] is True
    assert meta["dataset_sources"] == ["chakmauchit/electron-corpus-300m"]

    nb = json.loads((out / "train_300m.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "'--nproc_per_node=2'" in code
    assert "'--max-steps', '50'" in code
    assert "'--max-hours', '7.5'" in code
    assert "configs/electron-300m.json" in code
    assert "no code data" in code
    assert "'--resume'" in code


def test_300m_kernel_mounts_checkpoint_dataset_when_given(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_300m_kernel(username="chakmauchit",
                               ckpt_dataset="chakmauchit/electron-ckpt-300m")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["chakmauchit/electron-corpus-300m",
                                       "chakmauchit/electron-ckpt-300m"]


def test_300m_kernel_compile_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_300m_kernel(username="chakmauchit", compile_model=True)
    nb = json.loads((out / "train_300m.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "cmd.append('--compile')" in code


def test_300m_kernel_asserts_expected_step(tmp_path, monkeypatch):
    monkeypatch.setattr(bk, "KAGGLE", tmp_path)
    out = bk.build_300m_kernel(username="deepikalobo", expected_step=15232)
    nb = json.loads((out / "train_300m.ipynb").read_text())
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "stale checkpoint mounted" in code
    assert "== 15232" in code
    assert "expected 15232" in code
