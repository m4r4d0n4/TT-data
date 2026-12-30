"""Configuration and filesystem layout for TT-data."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_data_dir() -> Path:
    env_val = os.environ.get("TT_DATA_DIR")
    if env_val:
        return Path(env_val).expanduser().resolve()
    # Repo root is two levels above backend/src/tt_data/config.py -> backend/ -> repo/
    return (Path(__file__).resolve().parents[3] / "data").resolve()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    sources_dir: Path
    matches_dir: Path
    db_path: Path

    @classmethod
    def from_data_dir(cls, data_dir: Path | None = None) -> Settings:
        root = (data_dir or _default_data_dir()).resolve()
        sources = root / "sources"
        matches = root / "matches"
        db_path = root / "state.json"
        sources.mkdir(parents=True, exist_ok=True)
        matches.mkdir(parents=True, exist_ok=True)
        return cls(
            data_dir=root,
            sources_dir=sources,
            matches_dir=matches,
            db_path=db_path,
        )
