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
