from __future__ import annotations

from pathlib import Path

import pytest

from tt_data.pipeline import ingest
from tt_data.pipeline.frames import iter_samples, read_frame


@pytest.mark.parametrize(
    ("url", "ok"),
    [
        ("https://www.youtube.com/live/ABCDEFGHIJK", True),
        ("https://youtu.be/ABCDEFGHIJK", True),
        ("https://m.youtube.com/watch?v=ABCDEFGHIJK", True),
        ("/home/user/video.mp4", False),
        ("https://example.com/youtube.com/x", False),
    ],
)
def test_is_youtube_url(url: str, ok: bool) -> None:
    assert ingest.is_youtube_url(url) is ok


def test_format_selectors_cap_height() -> None:
    assert "height<=360" in ingest.proxy_format(360)
    assert "+ba" not in ingest.proxy_format(360)  # proxy is video-only
    assert "height<=1080" in ingest.hq_format(1080)
    assert "+ba" in ingest.hq_format(1080)


def test_ffmpeg_available() -> None:
    assert Path(ingest.ffmpeg_exe()).exists()


def test_local_proxy_cut_and_frames(synthetic_video: Path, tmp_path: Path) -> None:
    proxy = ingest.make_local_proxy(synthetic_video, tmp_path / "proxy.mp4", height=144)
    info = ingest.probe_video(proxy)
    assert info.height == 144
    assert info.duration_sec == pytest.approx(40, abs=0.5)

    samples = list(iter_samples(proxy, 5.0))
    times = [t for t, _ in samples]
    # Keyframe-only sampling (proxy has a keyframe every 2 s): each sample is the first
    # keyframe at or after a fixed 5 s grid, so it never drifts more than one gap.
    assert 7 <= len(samples) <= 9
    assert times[0] == pytest.approx(0, abs=0.2)
    assert all(3.9 <= b - a <= 7.1 for a, b in zip(times, times[1:], strict=False))
    dense = [t for t, _ in iter_samples(proxy, 1.0)]
    assert len(dense) == pytest.approx(40, abs=1)

    frame, t = read_frame(proxy, 12.3)
    assert frame.shape[0] == 144
    assert t == pytest.approx(12.3, abs=0.15)

    clip = ingest.cut_local_section(synthetic_video, tmp_path / "clip.mp4", 10, 20)
    assert ingest.probe_video(clip).duration_sec == pytest.approx(10, abs=1.0)


def test_download_section_rejects_bad_range(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ingest.download_section("https://youtu.be/x", tmp_path / "a.mp4", 10, 5)


def test_use_full_download_policy() -> None:
    # Section covering most of the video -> full native download.
    assert ingest.use_full_download(900, 1000, 5e9, precise_cuts=False)
    # Small whole video -> full download even for a short section.
    assert ingest.use_full_download(60, 1000, 2e8, precise_cuts=False)
    # 4 h stream, 20 min section, 3 GB -> ranges.
    assert not ingest.use_full_download(1200, 14400, 3e9, precise_cuts=False)
    # Unknown size on a long stream -> ranges.
    assert not ingest.use_full_download(1200, 14400, 0, precise_cuts=False)
    # Precise cuts always go through ffmpeg ranges.
    assert not ingest.use_full_download(900, 1000, 2e8, precise_cuts=True)


SAMPLE_COOKIES = (
    "# Netscape HTTP Cookie File\n"
    ".youtube.com\tTRUE\t/\tTRUE\t1999999999\tSAPISID\tDUMMY_VALUE\n"
)


def test_cookies_validation_save_permissions_and_ydl_opts(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TT_YTDLP_COOKIES", raising=False)
    assert ingest.cookies_status(tmp_path) == (None, None)

    saved = ingest.save_cookies_file(tmp_path, SAMPLE_COOKIES)
    assert saved == tmp_path / "youtube_cookies.txt"
    assert (saved.stat().st_mode & 0o777) == 0o600
    assert ingest.cookies_status(tmp_path) == (saved, "file")
    assert ingest._base_ydl_opts(saved)["cookiefile"] == str(saved)

    # Env var takes precedence over data_dir file.
    env_file = tmp_path / "env_cookies.txt"
    env_file.write_text(SAMPLE_COOKIES, encoding="utf-8")
    monkeypatch.setenv("TT_YTDLP_COOKIES", str(env_file))
    assert ingest.cookies_status(tmp_path) == (env_file, "env")

    monkeypatch.delenv("TT_YTDLP_COOKIES")
    ingest.delete_cookies_file(tmp_path)
    assert ingest.cookies_status(tmp_path) == (None, None)


def test_cookies_validation_rejects_invalid_files() -> None:
    with pytest.raises(ValueError):
        ingest.validate_cookies_text("not a netscape cookie file")
    with pytest.raises(ValueError):
        ingest.validate_cookies_text(".example.com\tTRUE\t/\tTRUE\t0\tSID\t123\n")
    with pytest.raises(ValueError):
        ingest.validate_cookies_text(SAMPLE_COOKIES + "\x00")


def test_youtube_cookies_api_endpoints_never_expose_secret(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from tt_data.config import Settings
    from tt_data.main import create_app

    monkeypatch.delenv("TT_YTDLP_COOKIES", raising=False)
    app = create_app(Settings.from_data_dir(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/settings/youtube-cookies").json() == {
            "configured": False,
            "source": None,
        }
        bad = client.put("/api/settings/youtube-cookies", json={"content": "hello world"})
        assert bad.status_code == 400
        ok = client.put("/api/settings/youtube-cookies", json={"content": SAMPLE_COOKIES})
        assert ok.status_code == 200
        assert ok.json() == {"configured": True, "source": "file"}
        status = client.get("/api/settings/youtube-cookies").json()
        assert status == {"configured": True, "source": "file"}
        assert "DUMMY_VALUE" not in str(status)
        cleared = client.delete("/api/settings/youtube-cookies")
        assert cleared.status_code == 200
        assert cleared.json() == {"configured": False, "source": None}


def test_signin_error_translation_and_isolated_cookie_copy(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="YouTube pide iniciar sesión"):
        ingest._raise_if_yt_signin(
            RuntimeError("ERROR: [youtube] xyz: Sign in to confirm you're not a bot.")
        )
    # Unrelated errors are left untouched.
    ingest._raise_if_yt_signin(RuntimeError("network timeout"))

    saved = ingest.save_cookies_file(tmp_path, SAMPLE_COOKIES)
    with ingest._cookie_copy(saved) as copy_path:
        assert copy_path is not None and copy_path != saved
        assert (copy_path.stat().st_mode & 0o777) == 0o600
        copy_path.write_text("mutated-by-ytdlp", encoding="utf-8")
    assert not copy_path.exists()
    assert saved.read_text(encoding="utf-8") == SAMPLE_COOKIES
