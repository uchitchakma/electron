"""Checks for the device backend guard (no TPU needed locally)."""
import torch
from electron import backends


def test_verify_tpu_rejects_non_xla_unchanged():
    dev = torch.device("cpu")
    assert backends.verify_tpu_device(dev) is dev


def test_verify_tpu_raises_on_cpu_backend(monkeypatch):
    monkeypatch.setattr(backends, "xla_device_type", lambda: "CPU")
    try:
        backends.verify_tpu_device(torch.device("xla:0"))
    except RuntimeError as e:
        assert "PJRT" in str(e)
    else:
        raise AssertionError("expected RuntimeError for XLA-on-CPU fallback")
