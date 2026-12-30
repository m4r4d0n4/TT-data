"""Video ingest: YouTube metadata, light proxy download and selective HQ extraction.

Everything here is synchronous and meant to run inside a background job. Progress is
reported through an optional ``progress(fraction, message)`` callback.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import av

Progress = Callable[[float, str], None]

_YOUTUBE_RE = re.compile(r"^https?://([a-z0-9-]+\.)?(youtube\.com|youtu\.be)/", re.IGNORECASE)
COOKIES_FILENAME = "youtube_cookies.txt"
MAX_COOKIES_BYTES = 512 * 1024
_YT_COOKIE_DOMAINS = ("youtube.com", "google.com")


def cookies_status(
    data_dir: Path | None = None,
) -> tuple[Path | None, Literal["env", "file", None]]:
    """Return active Netscape cookies.txt path and its source, or (None, None)."""
    env_path = os.environ.get("TT_YTDLP_COOKIES", "").strip()
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate, "env"
    if data_dir is not None:
        candidate = data_dir / COOKIES_FILENAME
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate, "file"
    return None, None


def validate_cookies_text(content: str) -> str:
    """Validate Netscape-format YouTube cookies.txt content."""
    text = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in text:
        raise ValueError("El fichero no parece un cookies.txt válido de YouTube (formato Netscape)")
    raw = text.encode("utf-8")
    if not raw.strip() or len(raw) > MAX_COOKIES_BYTES:
        raise ValueError("El fichero cookies.txt está vacío o supera 512 KB")
    yt_lines = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") and not stripped.startswith("#HttpOnly_"):
            continue
        cookie_line = stripped.removeprefix("#HttpOnly_")
        parts = cookie_line.split("\t")
        if len(parts) != 7:
            raise ValueError(
                "El fichero no parece un cookies.txt válido de YouTube (formato Netscape)"
            )
        domain = parts[0].lstrip(".").lower()
        if any(domain == d or domain.endswith(f".{d}") for d in _YT_COOKIE_DOMAINS):
            yt_lines += 1
    if yt_lines == 0:
        raise ValueError("El fichero no contiene cookies de YouTube o Google")
    return text if text.endswith("\n") else text + "\n"


def save_cookies_file(data_dir: Path, content: str) -> Path:
    """Validate and atomically write youtube_cookies.txt with 0600 permissions."""
    cleaned = validate_cookies_text(content)
    data_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".yt-cookies-", dir=data_dir)
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(cleaned)
        target = data_dir / COOKIES_FILENAME
        os.replace(tmp_path, target)
        return target
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def delete_cookies_file(data_dir: Path) -> None:
    (data_dir / COOKIES_FILENAME).unlink(missing_ok=True)


def _raise_if_yt_signin(exc: Exception) -> None:
    msg = str(exc).lower()
    if "sign in to confirm" in msg or "not a bot" in msg:
        raise RuntimeError(
            "YouTube pide iniciar sesión. Sube tu cookies.txt en Opciones "
            "o importa el vídeo desde local."
        ) from exc


@contextmanager
def _cookie_copy(cookiefile: Path | None) -> Iterator[Path | None]:
    """Give yt-dlp an isolated 0600 copy so it never mutates or races on the user's file."""
    if cookiefile is None or not cookiefile.is_file():
        yield None
        return
    fd, tmp_name = tempfile.mkstemp(prefix=".yt-cookies-run-")
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as out, cookiefile.open("rb") as src:
            shutil.copyfileobj(src, out)
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def _noop(_p: float, _m: str) -> None:
    return None


def is_youtube_url(value: str) -> bool:
    return bool(_YOUTUBE_RE.match(value.strip()))


def ffmpeg_exe() -> str:
    """ffmpeg binary: system one if present, otherwise the one bundled by imageio-ffmpeg."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg_location() -> str:
    """Directory containing an executable literally named ``ffmpeg`` (what yt-dlp expects).

    The imageio-ffmpeg binary has a versioned file name, so it is symlinked into a cache
    directory. A system ffmpeg is used directly.
    """
    exe = Path(ffmpeg_exe())
    if exe.name == "ffmpeg":
        return str(exe.parent)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tt-data" / "bin"
    cache.mkdir(parents=True, exist_ok=True)
    link = cache / "ffmpeg"
    if not link.exists() or link.resolve() != exe.resolve():
        link.unlink(missing_ok=True)
        link.symlink_to(exe)
    return str(cache)


def deno_exe() -> str | None:
    """deno binary installed in the venv (``deno`` PyPI package) or on PATH."""
    venv_bin = Path(sys.executable).parent / "deno"
    if venv_bin.exists():
        return str(venv_bin)
    return shutil.which("deno")


def _ensure_ffmpeg_on_path() -> str:
    """yt-dlp's FFmpegFD.available() ignores ``ffmpeg_location`` and looks at PATH only."""
    location = ffmpeg_location()
    parts = os.environ.get("PATH", "").split(os.pathsep)
    if location not in parts:
        os.environ["PATH"] = os.pathsep.join([location, *parts])
    return location


def _base_ydl_opts(cookiefile: Path | None = None) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "ffmpeg_location": _ensure_ffmpeg_on_path(),
    }
    deno = deno_exe()
    if deno:
        opts["js_runtimes"] = {"deno": {"path": deno}}
    if cookiefile is not None and cookiefile.is_file():
        opts["cookiefile"] = str(cookiefile)
    return opts


@dataclass
class VideoMetadata:
    url: str
    video_id: str | None
    title: str
    duration_sec: float
    thumbnail_url: str | None
    max_height: int | None
    fps: float | None


def fetch_metadata(url: str, cookiefile: Path | None = None) -> VideoMetadata:
    import yt_dlp

    try:
        with _cookie_copy(cookiefile) as cookies, yt_dlp.YoutubeDL(_base_ydl_opts(cookies)) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        _raise_if_yt_signin(exc)
        raise
    if info is None:
        raise RuntimeError("yt-dlp no devolvió metadatos")
    if info.get("live_status") == "is_live":
        raise RuntimeError("El directo sigue en emisión; espera a que termine para importarlo")
    heights = [f.get("height") for f in info.get("formats", []) if f.get("vcodec") != "none"]
    heights = [h for h in heights if isinstance(h, int)]
    return VideoMetadata(
        url=info.get("webpage_url") or url,
        video_id=info.get("id"),
        title=info.get("title") or "Sin título",
        duration_sec=float(info.get("duration") or 0.0),
        thumbnail_url=info.get("thumbnail"),
        max_height=max(heights) if heights else None,
        fps=float(info["fps"]) if info.get("fps") else None,
    )


def _progress_hook(progress: Progress, lo: float, hi: float, label: str) -> Callable[[dict], None]:
    def hook(d: dict) -> None:
        if d.get("status") != "downloading":
            return
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        done = d.get("downloaded_bytes") or 0
        if total:
            frac = min(1.0, done / total)
            progress(lo + (hi - lo) * frac, f"{label}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")
        else:
            progress(lo, f"{label}: {done / 1e6:.0f} MB")

    return hook


def _find_output(dest_dir: Path, stem: str) -> Path:
    for ext in ("mp4", "mkv", "webm"):
        candidate = dest_dir / f"{stem}.{ext}"
        if candidate.exists():
            return candidate
    raise RuntimeError(f"No se encontró el fichero descargado {stem}.* en {dest_dir}")


def proxy_format(height: int) -> str:
    """Video-only, H.264 (fast seeking in browsers/OpenCV), at most ``height`` lines."""
    return (
        f"bv[height<={height}][vcodec^=avc1][protocol^=https]/"
        f"bv[height<={height}][vcodec^=avc1]/bv*[height<={height}][vcodec^=avc1]/"
        f"bv*[height<={height}]/b[height<={height}]/wv*"
    )


def hq_format(max_height: int) -> str:
    return (
        f"bv*[height<={max_height}][vcodec^=avc1]+ba[ext=m4a]/"
        f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b"
    )


def download_proxy(
    url: str,
    dest: Path,
    height: int = 360,
    progress: Progress = _noop,
    cookiefile: Path | None = None,
) -> Path:
    """Download a light video-only proxy (default 360p) for browsing and player search."""
    import yt_dlp

    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.stem
    try:
        with _cookie_copy(cookiefile) as cookies:
            opts = _base_ydl_opts(cookies) | {
                "format": proxy_format(height),
                "outtmpl": str(dest.parent / f"{stem}.%(ext)s"),
                "merge_output_format": "mp4",
                "progress_hooks": [_progress_hook(progress, 0.05, 0.95, f"Proxy {height}p")],
                "overwrites": True,
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
    except Exception as exc:
        _raise_if_yt_signin(exc)
        raise
    out = _find_output(dest.parent, stem)
    if out != dest:
        out.replace(dest)
    return dest


# ffmpeg range downloads are throttled by YouTube to ~2x playback speed, while yt-dlp's
# native chunked downloader runs ~50-100x faster. So when the section is most of the
# video, or the whole video is small enough, download everything and cut locally. Long
# streams with a short section keep using ranges (no gigabytes on disk).
FULL_DOWNLOAD_RATIO = 0.6
FULL_DOWNLOAD_MAX_BYTES = 1.5e9


def use_full_download(
    section_sec: float, duration_sec: float, total_bytes: float, precise_cuts: bool
) -> bool:
    if precise_cuts or duration_sec <= 0:
        return False
    if section_sec / duration_sec >= FULL_DOWNLOAD_RATIO:
        return True
    return 0 < total_bytes <= FULL_DOWNLOAD_MAX_BYTES


def _watch_size(
    folder: Path, stem: str, expected_bytes: float, progress: Progress, label: str
) -> tuple[threading.Event, threading.Thread]:
    """Report progress from the size of the partial files while ffmpeg downloads."""
    stop = threading.Event()

    def run() -> None:
        while not stop.wait(1.0):
            done = sum(f.stat().st_size for f in folder.glob(f"{stem}*") if f.is_file())
            frac = min(0.99, done / expected_bytes) if expected_bytes else 0.0
            msg = f"{label}: {done / 1e6:.0f}"
            msg += f"/{expected_bytes / 1e6:.0f} MB (aprox.)" if expected_bytes else " MB"
            progress(0.05 + 0.85 * frac, msg)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return stop, thread


def download_section(
    url: str,
    dest: Path,
    start_sec: float,
    end_sec: float,
    max_height: int = 1080,
    precise_cuts: bool = False,
    progress: Progress = _noop,
    cookiefile: Path | None = None,
) -> Path:
    """Download only ``[start_sec, end_sec]`` at up to ``max_height`` with audio.

    Without ``precise_cuts`` the stream is copied, so the clip may start at the keyframe
    just before ``start_sec``; with it ffmpeg re-encodes around the cut points.
    """
    import yt_dlp
    from yt_dlp.utils import download_range_func

    if end_sec <= start_sec:
        raise ValueError("end_sec debe ser mayor que start_sec")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stem = dest.stem
    label = f"Tramo {max_height}p"
    progress(0.02, f"Preparando descarga {start_sec:.0f}-{end_sec:.0f} s en {max_height}p")
    with _cookie_copy(cookiefile) as cookies:
        base = _base_ydl_opts(cookies) | {
            "format": hq_format(max_height),
            "merge_output_format": "mp4",
            "overwrites": True,
        }
        try:
            with yt_dlp.YoutubeDL(base) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as exc:
            _raise_if_yt_signin(exc)
            raise
        if info is None:
            raise RuntimeError("yt-dlp no devolvió metadatos")
        duration = float(info.get("duration") or 0.0)
        formats = info.get("requested_formats") or [info]
        total_bytes = float(
            sum(f.get("filesize") or f.get("filesize_approx") or 0 for f in formats)
        )
        section = end_sec - start_sec

        if use_full_download(section, duration, total_bytes, precise_cuts):
            full_stem = f"{stem}.full"
            opts = base | {
                "outtmpl": str(dest.parent / f"{full_stem}.%(ext)s"),
                "progress_hooks": [_progress_hook(progress, 0.05, 0.9, label)],
            }
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.process_ie_result(info, download=True)
            except Exception as exc:
                _raise_if_yt_signin(exc)
                raise
            full = _find_output(dest.parent, full_stem)
            progress(0.92, "Recortando el tramo")
            if start_sec <= 0.5 and end_sec >= duration - 0.5:
                full.replace(dest)
            else:
                cut_local_section(full, dest, start_sec, end_sec)
                full.unlink(missing_ok=True)
            return dest

        opts = base | {
            "outtmpl": str(dest.parent / f"{stem}.%(ext)s"),
            "download_ranges": download_range_func(None, [(float(start_sec), float(end_sec))]),
            "force_keyframes_at_cuts": precise_cuts,
        }
        expected = total_bytes * section / duration if duration else 0.0
        stop, thread = _watch_size(dest.parent, stem, expected, progress, label)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.process_ie_result(info, download=True)
        except Exception as exc:
            _raise_if_yt_signin(exc)
            raise
        finally:
            stop.set()
            thread.join(timeout=2)
    out = _find_output(dest.parent, stem)
    if out != dest:
        out.replace(dest)
    return dest


# --- Local files -----------------------------------------------------------------------


def _run_ffmpeg(args: list[str]) -> None:
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg falló: {proc.stderr.strip()[-500:]}")


def make_local_proxy(src: Path, dest: Path, height: int = 360) -> Path:
    """Transcode a local video to a light H.264 proxy (keyframe every 2 s, no audio)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-i",
            str(src),
            "-an",
            "-vf",
            f"scale=-2:{height}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "28",
            "-force_key_frames",
            "expr:gte(t,n_forced*2)",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )
    return dest


def cut_local_section(src: Path, dest: Path, start_sec: float, end_sec: float) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run_ffmpeg(
        [
            "-ss",
            f"{start_sec:.3f}",
            "-to",
            f"{end_sec:.3f}",
            "-i",
            str(src),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )
    return dest


def filter_video(src: Path, dest: Path, filters: str) -> Path:
    """Encode again through some ffmpeg filters, keeping the times and the sound."""
    quality = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    keyframes = ["-force_key_frames", "expr:gte(t,n_forced*2)"]
    rest = ["-c:a", "copy", "-fps_mode", "passthrough", "-movflags", "+faststart"]
    _run_ffmpeg(["-i", str(src), "-vf", filters, *quality, *keyframes, *rest, str(dest)])
    return dest


@dataclass
class ProbeResult:
    width: int
    height: int
    fps: float
    duration_sec: float


def probe_video(path: Path) -> ProbeResult:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0.0)
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / 1_000_000
        else:
            duration = 0.0
        return ProbeResult(
            width=int(stream.codec_context.width),
            height=int(stream.codec_context.height),
            fps=fps,
            duration_sec=duration,
        )
