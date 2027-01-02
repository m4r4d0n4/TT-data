"""Standalone PyTorch accelerator helper for isolated 3D worker processes.

Workers run inside ``data/tools/bodies/venv`` with ``PYTHONPATH`` stripped, so they
cannot import ``tt_data.device`` directly.
"""

from __future__ import annotations


def torch_device() -> str:
    """Return the best available PyTorch compute device: 'cuda', 'mps', or 'cpu'."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def batch_size(default: int, *, mps: int) -> int:
    """Cap batch size on MPS to keep unified memory comfortable on 16 GB Macs."""
    return min(default, mps) if torch_device() == "mps" else default


def empty_cache() -> None:
    """Release idle MPS cache buffers between worker batches/rallies."""
    if torch_device() != "mps":
        return
    try:
        import torch

        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass
