import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tt_data.pipeline import spin_pose

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "install_spin.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("install_spin", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_valid_pose_npz(path: Path) -> None:
    d = spin_pose.POSE_DIM
    arrays = {
        "mean": np.zeros((1, d), dtype=np.float32),
        "std": np.ones((1, d), dtype=np.float32),
        "n_members": np.array(1, dtype=np.int64),
        "m0_net.0.weight": np.zeros((8, d), dtype=np.float32),
        "m0_net.0.bias": np.zeros((8,), dtype=np.float32),
        "m0_net.1.weight": np.ones((8,), dtype=np.float32),
        "m0_net.1.bias": np.zeros((8,), dtype=np.float32),
        "m0_net.4.weight": np.zeros((4, 8), dtype=np.float32),
        "m0_net.4.bias": np.zeros((4,), dtype=np.float32),
        "m0_net.5.weight": np.ones((4,), dtype=np.float32),
        "m0_net.5.bias": np.zeros((4,), dtype=np.float32),
        "m0_net.8.weight": np.zeros((3, 4), dtype=np.float32),
        "m0_net.8.bias": np.zeros((3,), dtype=np.float32),
    }
    np.savez(path, **arrays)


def test_install_spin_verifies_hashes_and_installs_atomically(tmp_path, monkeypatch):
    mod = _load_script()
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    bigru = src / "bigru_best.pt"
    pose = src / "pose_spin.npz"
    bigru.write_bytes(b"fake-bigru-weights")
    _write_valid_pose_npz(pose)
    monkeypatch.setattr(
        mod,
        "WEIGHTS",
        {
            "bigru_best.pt": hashlib.sha256(bigru.read_bytes()).hexdigest(),
            "pose_spin.npz": hashlib.sha256(pose.read_bytes()).hexdigest(),
        },
    )
    out = mod.install(local_dir=src, dest=dst)
    assert out == dst
    assert (dst / "bigru_best.pt").read_bytes() == b"fake-bigru-weights"
    assert spin_pose.has_model(dst / "pose_spin.npz")


def test_install_spin_rejects_bad_hash_without_writing_destination(tmp_path):
    mod = _load_script()
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    (src / "bigru_best.pt").write_bytes(b"corrupted")
    _write_valid_pose_npz(src / "pose_spin.npz")
    with pytest.raises(ValueError, match="Hash mismatch"):
        mod.install(local_dir=src, dest=dst)
    assert not (dst / "bigru_best.pt").exists()
    assert not (dst / "pose_spin.npz").exists()
