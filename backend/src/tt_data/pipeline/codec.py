"""Shared H.264 FFmpeg encoder selection (macOS VideoToolbox with libx264 fallback)."""

from __future__ import annotations

import subprocess
import sys
from functools import lru_cache

# Map libx264 CRF levels used by TT-data to h264_videotoolbox -q:v (1..100, higher = better).
_CRF_TO_VT_Q = {
    18: 75,
    23: 65,
    28: 50,
}


def _crf_to_vt_q(crf: int) -> int:
    if crf in _CRF_TO_VT_Q:
        return _CRF_TO_VT_Q[crf]
    return max(35, min(85, round(115 - 2.2 * crf)))


@lru_cache(maxsize=4)
def _videotoolbox_available(exe: str) -> bool:
    """Return True iff macOS ``h264_videotoolbox`` with ``-q:v`` succeeds on ``exe``."""
    if sys.platform != "darwin":
        return False
    cmd = [
        exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=black:s=64x64:d=0.1:r=10",
        "-frames:v",
        "1",
        "-c:v",
        "h264_videotoolbox",
        "-q:v",
        "65",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5.0, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def h264_encoder_args(
    *,
    crf: int = 23,
    preset: str = "veryfast",
    pix_fmt: str | None = "yuv420p",
    ffmpeg: str | None = None,
) -> list[str]:
    """Return FFmpeg H.264 video-encoder flags (VideoToolbox on macOS, libx264 elsewhere)."""
    if ffmpeg is None:
        from tt_data.pipeline.ingest import ffmpeg_exe

        exe = ffmpeg_exe()
    else:
        exe = ffmpeg

    if _videotoolbox_available(exe):
        return [
            "-c:v",
            "h264_videotoolbox",
            "-q:v",
            str(_crf_to_vt_q(crf)),
            "-pix_fmt",
            pix_fmt or "yuv420p",
        ]

    args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf)]
    if pix_fmt is not None:
        args += ["-pix_fmt", pix_fmt]
    return args
