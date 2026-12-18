"""Device backends: one training loop, CUDA / TPU (XLA) / MPS / CPU.

The DiLoCo protocol itself is device-agnostic (it exchanges float32 deltas on
CPU). Only the inner training loop needs per-device behaviour, collected here so
`electron.diloco` stays readable.
"""

from __future__ import annotations

import contextlib

import torch


def pick_device(requested: str = "auto") -> torch.device:
    """Resolve a device string, preferring a real TPU when set to auto.

    Never silently fall back to XLA-on-CPU: torch_xla defaults PJRT to CPU when
    the TPU plugin is not initialised, which looks like an "xla" device but runs
    orders of magnitude slower. `auto` only picks XLA when the backend really
    reports TPU; an explicit "xla" request is verified by `verify_tpu_device`.
    """
    if requested != "auto":
        return torch.device(requested)
    try:  # TPU first: on a TPU VM, torch.cuda is not available anyway
        import torch_xla.runtime as xr

        if xr.device_type() == "TPU":
            return xr.device()
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def xla_device_type() -> str | None:
    """PJRT backend name ('TPU', 'CPU', ...) or None if torch_xla is absent."""
    try:
        import torch_xla.runtime as xr

        return xr.device_type()
    except Exception:
        return None


def verify_tpu_device(device: torch.device) -> torch.device:
    """Raise unless `device` is XLA backed by real TPU silicon.

    Guards against the silent PJRT-on-CPU fallback: a kernel that requests TPU
    but runs on CPU must fail loudly instead of crawling at ~100 tok/s.
    """
    if device.type != "xla":
        return device
    kind = xla_device_type()
    if kind != "TPU":
        raise RuntimeError(
            f"XLA device requested but PJRT backend is {kind!r}, not 'TPU'. "
            "Set PJRT_DEVICE=TPU before importing torch_xla and check that "
            "libtpu is discoverable on this VM."
        )
    return device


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


def xla_world_size() -> int:
    """Data-parallel degree of the current XLA process (1 on a single-core VM)."""
    try:
        import torch_xla.core.xla_model as xm

        return xm.world_size()
    except Exception:
        return 1


def sync(t: torch.Tensor) -> float:
    """Materialise a scalar tensor as a float (forces a device sync; log sparingly)."""
    return float(t.detach())
