"""Unified installer for optional TT-data AI models.

Examples (Docker):
    docker compose exec tt-data python scripts/install_models.py --status
    docker compose exec tt-data python scripts/install_models.py --base
    docker compose exec tt-data python scripts/install_models.py --all

Examples (local, inside backend/):
    uv run --extra gpu python scripts/install_models.py --base
    uv run python scripts/install_models.py --only spin

``--base`` (default) installs table + wasb (sharing a single 1.2 GB download when PyTorch
is installed) plus spin-v3 (~0.9 MB, pure NumPy pose model works on CPU too).
``--all`` adds 3D player bodies (Multi-HMR 2, non-commercial use only) and 3D rackets.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from tt_data.config import Settings

SCRIPTS_DIR = Path(__file__).resolve().parent
UTT_URL = "https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/"

BASE_MODELS = ("table", "wasb", "spin")
ALL_MODELS = ("table", "wasb", "spin", "bodies", "rackets")
GPU_ONLY = {"table", "wasb"}


def model_status(data_dir: Path) -> dict[str, bool]:
    """Return whether each optional model is already installed under ``data_dir``."""
    return {
        "table": (data_dir / "weights" / "utt-table.pt2").exists(),
        "wasb": (data_dir / "weights" / "utt-wasb.pt2").exists(),
        "spin": (
            (data_dir / "tools" / "spin_dl" / "bigru_best.pt").exists()
            and (data_dir / "tools" / "spin_dl" / "pose_spin.npz").exists()
        ),
        "bodies": (data_dir / "tools" / "bodies" / "ready").exists(),
        "rackets": (data_dir / "tools" / "rackets" / "ready").exists(),
    }


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _download_utt_zip(dest: Path, timeout: float = 300.0) -> Path:
    print(f"[utt] Downloading shared 1.2 GB weights archive to {dest.name}...")
    req = urllib.request.Request(UTT_URL, headers={"User-Agent": "TT-data-installer/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)
    return dest


def _run_script(script_name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name), *(extra_args or [])]
    subprocess.run(cmd, check=True)


def install_selected(
    names: list[str],
    *,
    data_dir: Path | None = None,
    force: bool = False,
    weights_zip: Path | None = None,
) -> list[str]:
    """Install requested optional models in order, skipping any already present."""
    root = data_dir if data_dir is not None else Settings.from_data_dir().data_dir
    installed = model_status(root)
    torch_ok = _has_torch()
    ordered = [m for m in ALL_MODELS if m in names]
    done: list[str] = []

    todo = []
    for name in ordered:
        if installed[name] and not force:
            print(f"[{name}] already installed — skipping (use --force to reinstall)")
            continue
        if name in GPU_ONLY and not torch_ok:
            print(f"[{name}] requires PyTorch (--extra gpu / GPU image) — skipping")
            continue
        todo.append(name)

    if not todo:
        return done

    need_utt = [m for m in ("table", "wasb") if m in todo]
    with tempfile.TemporaryDirectory() as tmp_str:
        shared_zip = weights_zip
        if len(need_utt) == 2 and shared_zip is None:
            shared_zip = _download_utt_zip(Path(tmp_str) / "weights.zip")
        for name in todo:
            if name == "bodies":
                print("[bodies] Note: Multi-HMR 2 is licensed for non-commercial use only.")
            if name == "rackets" and not (installed["bodies"] or "bodies" in done):
                print("[rackets] requires bodies first — install 'bodies' before 'rackets'")
                continue
            print(f"[{name}] installing...")
            args = [str(shared_zip)] if (name in ("table", "wasb") and shared_zip) else []
            _run_script(f"install_{name}.py", args)
            done.append(name)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install optional TT-data AI models.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true", help="Show installed/missing models")
    group.add_argument(
        "--base",
        action="store_true",
        help="Install base models: table, wasb, spin (default)",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Install all models including 3D bodies (non-commercial) and rackets",
    )
    group.add_argument(
        "--only",
        nargs="+",
        choices=ALL_MODELS,
        help="Install only the listed models",
    )
    parser.add_argument("--force", action="store_true", help="Reinstall already-installed models")
    parser.add_argument("--weights-zip", type=Path, help="Local weights.zip for table/wasb")
    args = parser.parse_args(argv)

    data_dir = Settings.from_data_dir().data_dir
    if args.status:
        for name, present in model_status(data_dir).items():
            mark = "installed" if present else "missing"
            print(f"  {name:8s} {mark}")
        return 0

    if args.all:
        targets = list(ALL_MODELS)
    elif args.only:
        targets = list(args.only)
    else:
        targets = list(BASE_MODELS)

    try:
        install_selected(
            targets,
            data_dir=data_dir,
            force=args.force,
            weights_zip=args.weights_zip,
        )
    except (subprocess.CalledProcessError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
