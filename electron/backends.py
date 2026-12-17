"""Device backends: one training loop, CUDA / TPU (XLA) / MPS / CPU.

The DiLoCo protocol itself is device-agnostic (it exchanges float32 deltas on
CPU). Only the inner training loop needs per-device behaviour, collected here so
`electron.diloco` stays readable.
"""

from __future__ import annotations

import contextlib

import torch


def pick_device(requested: str = "auto") -> torch.device:
    """Resolve a device string, preferring an available TPU when set to auto."""
    if requested != "auto":
        return torch.device(requested)
    try:  # TPU first: on a TPU VM, torch.cuda is not available anyway
        import torch_xla.core.xla_model as xm

        return xm.xla_device()
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def is_xla(device: torch.device) -> bool:
    return device.type == "xla"


def autocast(device: torch.device, dtype: str = "auto"):
    """Mixed-precision context: bf16 on TPU/XLA, fp16 on T4-class CUDA, none elsewhere."""
    if is_xla(device):
        return torch.autocast("xla", dtype=torch.bfloat16)
    if device.type != "cuda":
        return contextlib.nullcontext()
    if dtype == "auto":
        native_bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
        dtype = "bf16" if native_bf16 else "fp16"
    torch_dtype = torch.bfloat16 if dtype == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=torch_dtype)


def needs_scaler(device: torch.device, dtype: str = "auto") -> bool:
    """GradScaler is only needed for fp16 (T4-class GPUs); bf16 and XLA don't need it."""
    if device.type != "cuda" or is_xla(device):
        return False
    if dtype == "bf16":
        return False
    if dtype == "fp16":
        return True
    return not (torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8)


def optimizer_step(optimizer, device: torch.device, scaler=None) -> None:
    """One optimizer step, TPU-aware."""
    if scaler is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for g in optimizer.param_groups for p in g["params"]], 1.0)
        scaler.step(optimizer)
        scaler.update()
        return
    if is_xla(device):
        import torch_xla.core.xla_model as xm

        xm.optimizer_step(optimizer)
    else:
        optimizer.step()


def mark_step(device: torch.device) -> None:
    """Force execution of the lazy XLA graph (no-op on eager backends)."""
    if is_xla(device):
        import torch_xla.core.xla_model as xm

        xm.mark_step()


def sync(t: torch.Tensor) -> float:
    """Materialise a scalar tensor as a float (forces a device sync; log sparingly)."""
    return float(t.detach())
