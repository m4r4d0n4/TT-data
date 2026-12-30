"""Audio-only clock and one-second JPEG sheets for phones forcing native fullscreen."""

import subprocess
import uuid
from pathlib import Path
from threading import Lock

import av
import cv2
import numpy as np

from .frames import encode_jpeg
from .ingest import ffmpeg_exe

_audio_lock = Lock()


def audio(path: Path) -> Path:
    dest = path.with_suffix(".inline.m4a")
    with _audio_lock:
        if dest.exists() and dest.stat().st_mtime_ns >= path.stat().st_mtime_ns:
            return dest
        tmp = dest.with_name(uuid.uuid4().hex + ".m4a")
        with av.open(str(path)) as container:
            stream = next(iter(container.streams.audio), None)
            duration = (container.duration or 0) / av.time_base
            codec = stream.codec_context.name if stream else None
        args = (
            ["-i", str(path)]
            if stream
            else ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(duration)]
        )
        try:
            subprocess.run(
                [
                    ffmpeg_exe(),
                    "-nostdin",
                    "-loglevel",
                    "error",
                    *args,
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-c:a",
                    "copy" if codec == "aac" else "aac",
                    "-movflags",
                    "+faststart",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest


def sheet(path: Path, second: int) -> bytes:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 3
        container.seek(int(second / stream.time_base), stream=stream, backward=True)
        scale = min(1, 768 / max(stream.codec_context.width, stream.codec_context.height))
        w, h = [
            max(1, round(n * scale))
            for n in (stream.codec_context.width, stream.codec_context.height)
        ]
        result = np.empty((4 * h, 4 * w, 3), dtype=np.uint8)
        index = 0
        tile = None
        for frame in container.decode(stream):
            t = float(frame.time or 0)
            if t + 0.001 < second + index / 16:
                continue
            tile = cv2.resize(frame.to_ndarray(format="bgr24"), (w, h))
            while index < 16 and t + 0.001 >= second + index / 16:
                row, col = divmod(index, 4)
                result[row * h : (row + 1) * h, col * w : (col + 1) * w] = tile
                index += 1
            if index == 16:
                break
        if tile is None:
            raise ValueError("Fuera del vídeo")
        for i in range(index, 16):
            row, col = divmod(i, 4)
            result[row * h : (row + 1) * h, col * w : (col + 1) * w] = tile
        return encode_jpeg(result, 82)
