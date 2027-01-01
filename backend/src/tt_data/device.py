"""PyTorch accelerator detection (CUDA -> MPS -> CPU) and precision policy."""

from __future__ import annotations

import subprocess
from functools import lru_cache


def torch_device() -> str:
    """Return the best available PyTorch compute device: 'cuda', 'mps', or 'cpu'."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def has_accelerator() -> bool:
    """True when either CUDA or Apple Silicon MPS is available."""
    return torch_device() != "cpu"


def use_half(device: str | None = None) -> bool:
    """Enable FP16 inference on CUDA only; MPS and CPU default safely to FP32."""
    dev = torch_device() if device is None else device
    return dev == "cuda"


def batch_size(default: int, *, mps: int = 8) -> int:
    """Cap batch size on MPS to keep unified memory comfortable on 16 GB Macs."""
    return min(default, mps) if torch_device() == "mps" else default


def empty_cache() -> None:
    """Release idle MPS cache buffers so alternating models don't pile up memory."""
    if torch_device() != "mps":
        return
    try:
        import torch

        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


@lru_cache(maxsize=1)
def _mps_device_name() -> str:
    brand = "Apple Silicon"
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            brand = proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return f"{brand} (MPS)"


def gpu_info() -> tuple[bool, str | None]:
    """Return ``(gpu_available, gpu_name)`` for ``/api/health``."""
    dev = torch_device()
    if dev == "cuda":
        try:
            import torch

            return True, torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            return True, "CUDA"
    if dev == "mps":
        return True, _mps_device_name()
    return False, None
