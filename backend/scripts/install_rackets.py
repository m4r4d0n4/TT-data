"""Install the model that finds the rackets of the 3D view, at data/tools/rackets.

    uv run python scripts/install_rackets.py [folder with the two files already downloaded]

RacketVision (MIT): https://github.com/OrcustD/RacketVision. It downloads 520 MB and keeps 150.
It runs in the environment of the bodies: install_bodies.py goes first. Without it, the rackets
are where the hand of the body model says.
"""

import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from tt_data.config import Settings

SOURCE = (
    "https://huggingface.co/linfeng302/RacketVision-Models/resolve/"
    "a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/"
)
WEIGHTS = {
    "detector.pt": (
        "epoch_300.pth",
        "e6ad74371259d844b11529a64b09052edaec4277ce9ebeeca64d77b9131a19cd",
    ),
    "points.pt": (
        "best_PCK_epoch_90.pth",
        "faab22d4c8753759a6c6d4b48241e97b560f5a1b4374ba5cd4074932801a51e2",
    ),
}
CLEANER = Path(__file__).resolve().parents[1] / "workers" / "racket_net.py"


def main():
    tools = Settings.from_data_dir().data_dir / "tools"
    python = tools / "bodies" / "venv" / "bin" / "python"
    if not python.exists():
        raise SystemExit("Antes hay que instalar los cuerpos: scripts/install_bodies.py")
    home = tools / "rackets"
    home.mkdir(parents=True, exist_ok=True)
    for name, (original, expected) in WEIGHTS.items():
        with tempfile.TemporaryDirectory(dir=home) as folder:
            file = Path(folder) / original
            if len(sys.argv) > 1:
                shutil.copyfile(Path(sys.argv[1]) / original, file)
            else:
                urllib.request.urlretrieve(SOURCE + original, file)
            with file.open("rb") as content:
                digest = hashlib.file_digest(content, "sha256").hexdigest()
            if digest != expected:
                raise ValueError(f"{original} no es el fichero esperado")
            made = Path(folder) / name
            subprocess.run([python, CLEANER, file, made], check=True)
            made.replace(home / name)
    # Written last: it tells the application that everything is in place.
    (home / "ready").write_text("ok")
    print(home)


if __name__ == "__main__":
    main()
