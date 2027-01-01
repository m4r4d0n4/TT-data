from __future__ import annotations

import subprocess

from tt_data.pipeline import codec


def test_non_macos_skips_probe_and_returns_exact_libx264_args(monkeypatch):
    codec._videotoolbox_available.cache_clear()
    called = False

    def fail_if_called(*_a, **_kw):
        nonlocal called
        called = True
        raise AssertionError("probe should not run off macOS")

    monkeypatch.setattr(codec.sys, "platform", "linux")
    monkeypatch.setattr(subprocess, "run", fail_if_called)

    assert codec.h264_encoder_args(crf=23, ffmpeg="/usr/bin/ffmpeg") == [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
    ]
    assert codec.h264_encoder_args(crf=28, pix_fmt=None, ffmpeg="/usr/bin/ffmpeg") == [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
    ]
    assert called is False
    codec._videotoolbox_available.cache_clear()


def test_macos_videotoolbox_quality_tiers_and_probe_caching(monkeypatch):
    codec._videotoolbox_available.cache_clear()
    probes: list[list[str]] = []

    def fake_run(cmd, **_kw):
        probes.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(codec.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert codec.h264_encoder_args(crf=18, ffmpeg="/opt/ffmpeg") == [
        "-c:v",
        "h264_videotoolbox",
        "-q:v",
        "75",
        "-pix_fmt",
        "yuv420p",
    ]
    assert codec.h264_encoder_args(crf=23, ffmpeg="/opt/ffmpeg") == [
        "-c:v",
        "h264_videotoolbox",
        "-q:v",
        "65",
        "-pix_fmt",
        "yuv420p",
    ]
    assert codec.h264_encoder_args(crf=28, pix_fmt=None, ffmpeg="/opt/ffmpeg") == [
        "-c:v",
        "h264_videotoolbox",
        "-q:v",
        "50",
        "-pix_fmt",
        "yuv420p",
    ]
    # Cached for identical ffmpeg binary path.
    assert len(probes) == 1
    assert "h264_videotoolbox" in probes[0]
    codec._videotoolbox_available.cache_clear()


def test_macos_probe_failure_falls_back_to_libx264(monkeypatch):
    codec._videotoolbox_available.cache_clear()
    monkeypatch.setattr(codec.sys, "platform", "darwin")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no vt"),
    )

    assert codec.h264_encoder_args(crf=23, ffmpeg="/bad/ffmpeg") == [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
    ]

    codec._videotoolbox_available.cache_clear()

    def raise_oserror(*_a, **_kw):
        raise OSError("missing binary")

    monkeypatch.setattr(subprocess, "run", raise_oserror)
    assert codec.h264_encoder_args(crf=18, ffmpeg="/missing/ffmpeg")[1] == "libx264"
    codec._videotoolbox_available.cache_clear()
