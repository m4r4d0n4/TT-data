"""Install the body model of the 3D view in its own environment, at data/tools/bodies.

    uv run python scripts/install_bodies.py [multihmr2.pt already downloaded]

Multi-HMR 2 (NAVER) is only licensed for NON-COMMERCIAL use, both the code and the weights:
https://github.com/naver/multi-hmr2. It takes about 8 GB of disk. Without it everything else
works, but there are no 3D bodies.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from tt_data.config import Settings

CODE = {
    "multi-hmr2": (
        "https://github.com/naver/multi-hmr2",
        "f066532d096034700e5ba8b7b1ca655729d3ea6e",
    ),
    "dinov3": (
        "https://github.com/facebookresearch/dinov3",
        "6876159a11b4df116f30f667f8c9888617df0751",
    ),
}
WEIGHTS = "https://download.europe.naverlabs.com/ComputerVision/MultiHMR/multihmr2.pt"
DIGEST = "fd2d9ab7010a5f590a3db2480f5f476fd3ec6afbbde80babbec0d821ba9763d6"
PACKAGES = [
    "torch==2.14.1",
    "torchvision==0.29.2",
    "anny==0.6.0",
    "numpy==2.2.6",
    "pillow==12.3.0",
    "tqdm==4.70.2",
    "roma==1.8.1",
    "einops==0.8.2",
    "scikit-learn==1.7.2",
    "warp-lang==1.19.0",
    "torchmetrics==1.9.0",
    "termcolor==3.3.0",
    "opencv-python-headless==5.1.0.95",
]


def run(*command):
    # The environment of this script must not leak into the new one.
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    subprocess.run([str(c) for c in command], check=True, env=env)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    home = Settings.from_data_dir().data_dir / "tools" / "bodies"
    home.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in CODE.items():
        folder = home / name
        if not (folder / ".git").is_dir():
            run("git", "init", "-q", folder)
            run("git", "-C", folder, "remote", "add", "origin", url)
        run("git", "-C", folder, "fetch", "-q", "--depth", "1", "origin", commit)
        run("git", "-C", folder, "checkout", "-q", commit)
    python = home / "venv" / "bin" / "python"
    if not python.exists():
        run("uv", "venv", "--python", "3.10", home / "venv")
    run("uv", "pip", "install", "--python", python, *PACKAGES)
    weights = home / "multihmr2.pt"
    if not weights.exists():
        part = weights.with_suffix(".part")
        if len(sys.argv) > 1:
            shutil.copyfile(Path(sys.argv[1]), part)
        else:
            urllib.request.urlretrieve(WEIGHTS, part)
        if digest(part) != DIGEST:
            part.unlink()
            raise ValueError("Los pesos descargados no son los esperados")
        part.replace(weights)
    # Written last: it tells the application that everything is in place.
    (home / "ready").write_text("ok")
    print(home)


if __name__ == "__main__":
    main()
