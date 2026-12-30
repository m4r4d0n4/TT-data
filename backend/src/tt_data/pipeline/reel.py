"""Export a filtered list of match rallies as a single shareable MP4 highlight reel."""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import av

from tt_data.pipeline.ingest import ffmpeg_exe

MAX_REEL_SEC = 600.0
MERGE_GAP_SEC = 0.25
MIN_CLIP_SEC = 0.1


def safe_filename(title: str) -> str:
    """Turn an arbitrary Spanish/English playlist title into an ASCII-safe .mp4 filename."""
    ascii_text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", ascii_text).strip("-_").lower()
    slug = re.sub(r"-{2,}", "-", slug)[:60].strip("-_")
    return f"{slug or 'jugadas'}.mp4"


def normalize_clips(
    clips: Sequence[tuple[float, float]],
    duration: float,
) -> list[tuple[float, float]]:
    """Clamp to video bounds, sort chronologically, merge close overlaps and cap duration."""
    cleaned: list[tuple[float, float]] = []
    for raw_start, raw_end in clips:
        s = max(0.0, float(raw_start))
        e = float(raw_end)
        if duration > 0:
            e = min(e, duration)
        if e - s >= MIN_CLIP_SEC:
            cleaned.append((s, e))
    if not cleaned:
        raise ValueError("No hay jugadas válidas para exportar")
    cleaned.sort(key=lambda item: item[0])
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + MERGE_GAP_SEC:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    total = sum(e - s for s, e in merged)
    if total > MAX_REEL_SEC:
        raise ValueError("El recopilatorio supera los 10 minutos")
    return merged


def _probe_video(source: Path) -> tuple[float, bool]:
    with av.open(str(source)) as container:
        duration = float(container.duration / 1_000_000) if container.duration else 0.0
        if duration <= 0 and container.streams.video:
            stream = container.streams.video[0]
            if stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
        has_audio = len(container.streams.audio) > 0
    return duration, has_audio


def _run_ffmpeg(cmd: list[str], timeout_sec: float) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        raise RuntimeError(f"ffmpeg failed: {tail}")


def build_reel(
    source: Path,
    clips: Sequence[tuple[float, float]],
    dest: Path,
    timeout_sec: float = 180.0,
) -> Path:
    """Cut and concatenate the given time ranges into a web/mobile-friendly H.264 MP4."""
    duration, has_audio = _probe_video(source)
    segments = normalize_clips(clips, duration)
    exe = ffmpeg_exe()
    dest.parent.mkdir(parents=True, exist_ok=True)
    total_sec = sum(e - s for s, e in segments)
    deadline = time.monotonic() + max(timeout_sec, 60.0 + total_sec * 1.5)

    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp_str:
        tmp = Path(tmp_str)
        part_paths: list[Path] = []
        for idx, (start, end) in enumerate(segments):
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                raise RuntimeError("ffmpeg timed out while building reel")
            part = tmp / f"seg_{idx:03d}.mp4"
            cmd = [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start:.3f}",
                "-t",
                f"{end - start:.3f}",
                "-i",
                str(source),
                "-map",
                "0:v:0",
            ]
            if has_audio:
                cmd += [
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "128k",
                ]
            else:
                cmd += ["-an"]
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
                "-movflags",
                "+faststart",
                str(part),
            ]
            _run_ffmpeg(cmd, timeout_sec=remaining)
            part_paths.append(part)

        if len(part_paths) == 1:
            part_paths[0].replace(dest)
            return dest

        list_file = tmp / "list.txt"
        list_file.write_text(
            "\n".join(f"file '{p.name}'" for p in part_paths) + "\n",
            encoding="utf-8",
        )
        concat_tmp = tmp / "reel.mp4"
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            raise RuntimeError("ffmpeg timed out while concatenating reel")
        _run_ffmpeg(
            [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(concat_tmp),
            ],
            timeout_sec=min(60.0, remaining),
        )
        concat_tmp.replace(dest)
    return dest
