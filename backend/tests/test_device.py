from __future__ import annotations

import builtins
import subprocess
import sys
from types import SimpleNamespace

from tt_data import device


def _fake_torch(*, cuda: bool = False, mps: bool = False, cuda_name: str = "RTX 3060"):
    return SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            get_device_name=lambda _idx: cuda_name,
        ),
        backends=SimpleNamespace(
            mps=SimpleNamespace(is_available=lambda: mps),
        ),
    )


def test_device_priority_cuda_over_mps_over_cpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True))
    assert device.torch_device() == "cuda"
    assert device.has_accelerator() is True
    assert device.use_half() is True
    assert device.gpu_info() == (True, "RTX 3060")

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    assert device.torch_device() == "mps"
    assert device.has_accelerator() is True
    assert device.use_half() is False
    assert device.use_half("cuda") is True
    assert device.use_half("mps") is False

    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=False))
    assert device.torch_device() == "cpu"
    assert device.has_accelerator() is False
    assert device.use_half() is False
    assert device.gpu_info() == (False, None)


def test_missing_torch_falls_back_to_cpu(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert device.torch_device() == "cpu"
    assert device.has_accelerator() is False
    assert device.use_half() is False
    assert device.gpu_info() == (False, None)


def test_gpu_info_mps_uses_sysctl_brand_and_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=True))
    device._mps_device_name.cache_clear()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="Apple M4\n", stderr=""),
    )
    assert device.gpu_info() == (True, "Apple M4 (MPS)")

    device._mps_device_name.cache_clear()

    def raise_oserror(*_a, **_kw):
        raise OSError("sysctl missing")

    monkeypatch.setattr(subprocess, "run", raise_oserror)
    assert device.gpu_info() == (True, "Apple Silicon (MPS)")
    device._mps_device_name.cache_clear()


def test_batch_size_and_empty_cache_only_act_on_mps(monkeypatch):
    cleared = []
    fake_mps = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(empty_cache=lambda: cleared.append("mps")),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_mps)
    assert device.batch_size(16) == 8
    assert device.batch_size(4) == 4
    device.empty_cache()
    assert cleared == ["mps"]

    # CUDA keeps full default batch size and skips mps.empty_cache().
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True))
    assert device.batch_size(16) == 16
    device.empty_cache()
    assert cleared == ["mps"]

    # CPU keeps default batch size and skips mps.empty_cache().
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=False, mps=False))
    assert device.batch_size(16) == 16
    device.empty_cache()
    assert cleared == ["mps"]
