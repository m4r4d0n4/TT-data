"""Install the optional 3D spin models (BiGRU warm-start + 2D pose cascade) in data/tools/spin_dl.

    uv run python scripts/install_spin.py [folder with bigru_best.pt and pose_spin.npz]

Downloads ~0.9 MB from the TT-data GitHub release (AGPL-3.0) and verifies SHA-256 checksums.
Without these weights, TT-data still estimates 3D spin using pure-NumPy flight & bounce physics.
``pose_spin.npz`` runs in pure NumPy (works on CPU and GPU); ``bigru_best.pt`` activates
automatically when PyTorch is installed.
"""

import hashlib
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from tt_data.config import Settings
from tt_data.pipeline import spin_pose

RELEASE = "https://github.com/m4r4d0n4/TT-data/releases/download/spin-v3-weights/"
WEIGHTS = {
    "bigru_best.pt": "df5c88022cab00b18b362e5b878ad2486808b679b3f283926e52d1cec1f1e51b",
    "pose_spin.npz": "fa68ee78252d9f9679a5955f7f6d06c438681553e595da0763e9fa44b7144bf0",
}


def _download(url: str, dest: Path, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "TT-data-installer/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def install(
    local_dir: Path | None = None,
    dest: Path | None = None,
    base_url: str = RELEASE,
) -> Path:
    target = dest if dest is not None else Settings.from_data_dir().data_dir / "tools" / "spin_dl"
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as folder:
        staged: list[tuple[Path, Path]] = []
        for name, expected in WEIGHTS.items():
            tmp_file = Path(folder) / name
            if local_dir is not None:
                shutil.copyfile(local_dir / name, tmp_file)
            else:
                _download(base_url + name, tmp_file)
            with tmp_file.open("rb") as content:
                digest = hashlib.file_digest(content, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"Hash mismatch for {name}: got {digest}")
            staged.append((tmp_file, target / name))
        pose_tmp = Path(folder) / "pose_spin.npz"
        if not spin_pose.has_model(pose_tmp):
            raise ValueError("pose_spin.npz failed model validation")
        for src, dst in staged:
            src.replace(dst)
    return target


def main() -> None:
    local_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    out = install(local_dir=local_dir)
    print(out)


if __name__ == "__main__":
    main()
