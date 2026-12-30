"""Frame access helpers built on PyAV (accurate seeking + fast keyframe-only sampling)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import av
import cv2
import numpy as np


def read_frame(path: Path, time_sec: float) -> tuple[np.ndarray, float]:
    """Return the first decoded BGR frame at or after ``time_sec`` and its timestamp."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        target = max(0.0, float(time_sec))
        if stream.time_base is not None:
            container.seek(int(target / stream.time_base), stream=stream, backward=True)
        last: tuple[np.ndarray, float] | None = None
        for frame in container.decode(stream):
            t = float(frame.time or 0.0)
            last = (frame.to_ndarray(format="bgr24"), t)
            if t + 1e-3 >= target:
                return last
        if last is None:
            raise ValueError(f"No se pudo leer ningún frame de {path}")
        return last


def encode_jpeg(image: np.ndarray, quality: int = 88, max_width: int | None = None) -> bytes:
    if max_width and image.shape[1] > max_width:
        scale = max_width / image.shape[1]
        image = cv2.resize(image, (max_width, round(image.shape[0] * scale)), cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("No se pudo codificar JPEG")
    return buf.tobytes()


def iter_samples(
    path: Path, interval_sec: float, start_sec: float = 0.0, end_sec: float | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(time, bgr_frame)`` roughly every ``interval_sec``.

    When the interval is at least the keyframe spacing, only keyframes are decoded, which
    makes scanning a 4 h 360p proxy take seconds instead of minutes.
    """
    keyframe_gap = _estimate_keyframe_gap(path)
    keyframes_only = keyframe_gap is not None and interval_sec >= keyframe_gap * 0.9
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        if keyframes_only:
            stream.codec_context.skip_frame = "NONKEY"
        if start_sec > 0 and stream.time_base is not None:
            container.seek(int(start_sec / stream.time_base), stream=stream, backward=True)
        next_t = start_sec
        for frame in container.decode(stream):
            t = float(frame.time or 0.0)
            if end_sec is not None and t > end_sec:
                break
            if t + 1e-3 < next_t:
                continue
            yield t, frame.to_ndarray(format="bgr24")
            # Keep a fixed grid but never fall behind (sparse keyframes).
            while next_t <= t + 1e-3:
                next_t += interval_sec


def _estimate_keyframe_gap(path: Path, probe_keyframes: int = 6) -> float | None:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONKEY"
        times: list[float] = []
        for frame in container.decode(stream):
            times.append(float(frame.time or 0.0))
            if len(times) >= probe_keyframes:
                break
    if len(times) < 3:
        return None
    return float(np.max(np.diff(times)))
