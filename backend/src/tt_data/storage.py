"""Thread-safe JSON persistence for sources and matches."""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from tt_data.config import Settings
from tt_data.models import CalibrationConfig, MatchSegment, PlayerSegmentCandidate, SourceVideo


class _StateDocument(BaseModel):
    sources: dict[str, SourceVideo] = Field(default_factory=dict)
    matches: dict[str, MatchSegment] = Field(default_factory=dict)


class Store:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self._state = self._load()

    def _load(self) -> _StateDocument:
        if not self.settings.db_path.exists():
            return _StateDocument()
        raw = json.loads(self.settings.db_path.read_text(encoding="utf-8"))
        return _StateDocument.model_validate(raw)

    def _save(self) -> None:
        tmp = self.settings.db_path.with_suffix(".tmp")
        tmp.write_text(self._state.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.settings.db_path)

    # --- Sources ---
    def list_sources(self) -> list[SourceVideo]:
        with self._lock:
            return sorted(self._state.sources.values(), key=lambda s: s.created_at, reverse=True)

    def get_source(self, source_id: str) -> SourceVideo | None:
        with self._lock:
            item = self._state.sources.get(source_id)
            return item.model_copy(deep=True) if item else None

    def upsert_source(self, source: SourceVideo) -> SourceVideo:
        with self._lock:
            self._state.sources[source.id] = source.model_copy(deep=True)
            self._save()
            return source.model_copy(deep=True)

    def update_source_segments(
        self, source_id: str, segments: list[PlayerSegmentCandidate]
    ) -> SourceVideo | None:
        with self._lock:
            src = self._state.sources.get(source_id)
            if not src:
                return None
            src.detected_segments = segments
            self._save()
            return src.model_copy(deep=True)

    def update_source(
        self, source_id: str, fn: Callable[[SourceVideo], None]
    ) -> SourceVideo | None:
        """Apply ``fn`` to the stored source atomically and persist it."""
        with self._lock:
            src = self._state.sources.get(source_id)
            if not src:
                return None
            fn(src)
            self._save()
            return src.model_copy(deep=True)

    def delete_source(self, source_id: str) -> bool:
        with self._lock:
            if source_id not in self._state.sources:
                return False
            del self._state.sources[source_id]
            self._save()
        shutil.rmtree(self.source_dir(source_id), ignore_errors=True)
        return True

    def source_dir(self, source_id: str) -> Path:
        path = self.settings.sources_dir / source_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def source_proxy_path(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "proxy.mp4"

    def source_scan_path(self, source_id: str) -> Path:
        return self.source_dir(source_id) / "scan.json"

    # --- Matches ---
    def list_matches(self) -> list[MatchSegment]:
        with self._lock:
            return sorted(self._state.matches.values(), key=lambda m: m.created_at, reverse=True)

    def get_match(self, match_id: str) -> MatchSegment | None:
        with self._lock:
            item = self._state.matches.get(match_id)
            return item.model_copy(deep=True) if item else None

    def upsert_match(self, match: MatchSegment) -> MatchSegment:
        with self._lock:
            self._state.matches[match.id] = match.model_copy(deep=True)
            self._save()
            return match.model_copy(deep=True)

    def update_match(
        self, match_id: str, fn: Callable[[MatchSegment], None]
    ) -> MatchSegment | None:
        with self._lock:
            match = self._state.matches.get(match_id)
            if not match:
                return None
            fn(match)
            self._save()
            return match.model_copy(deep=True)

    def set_match_calibration(
        self, match_id: str, calibration: CalibrationConfig
    ) -> MatchSegment | None:
        with self._lock:
            match = self._state.matches.get(match_id)
            if not match:
                return None
            match.calibration = calibration
            self._save()
            return match.model_copy(deep=True)

    def delete_match(self, match_id: str) -> bool:
        with self._lock:
            if match_id not in self._state.matches:
                return False
            del self._state.matches[match_id]
            self._save()
        shutil.rmtree(self.match_dir(match_id), ignore_errors=True)
        return True

    def match_dir(self, match_id: str) -> Path:
        path = self.settings.matches_dir / match_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def match_video_path(self, match_id: str) -> Path:
        return self.match_dir(match_id) / "match.mp4"
