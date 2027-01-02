"""Tests for the standalone worker device helper (CUDA -> MPS -> CPU)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
import _device  # noqa: E402


def _fake_torch(*, cuda: bool = False, mps: bool = False, cleared: list[str] | None = None):
    def _clear():
        if cleared is not None:
            cleared.append("mps")

    return SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        mps=SimpleNamespace(empty_cache=_clear),
    )


def test_torch_device_priority_cuda_over_mps_over_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True))
    assert _device.torch_device() == "cuda"

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    assert _device.torch_device() == "mps"

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=False))
    assert _device.torch_device() == "cpu"


def test_torch_device_handles_missing_mps_backend(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(),
        ),
    )
    assert _device.torch_device() == "cpu"


def test_batch_size_caps_on_mps_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    assert _device.batch_size(16, mps=8) == 8
    assert _device.batch_size(4, mps=8) == 4

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True))
    assert _device.batch_size(16, mps=8) == 16

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=False))
    assert _device.batch_size(16, mps=8) == 16


def test_empty_cache_acts_on_mps_only(monkeypatch):
    cleared: list[str] = []
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True, cleared=cleared))
    _device.empty_cache()
    assert cleared == ["mps"]

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True, cleared=cleared))
    _device.empty_cache()
    assert cleared == ["mps"]

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=False, cleared=cleared))
    _device.empty_cache()
    assert cleared == ["mps"]
