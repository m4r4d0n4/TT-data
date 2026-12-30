from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.models import MatchSegment
from tt_data.pipeline import reel


def _make_video(path: Path, seconds: float = 4.0, fps: int = 10, with_audio: bool = False) -> None:
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = 64
        vstream.height = 48
        vstream.pix_fmt = "yuv420p"
        astream = container.add_stream("aac", rate=48000) if with_audio else None
        for i in range(int(seconds * fps)):
            img = np.full((48, 64, 3), (i * 7) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        if astream is not None:
            n_samples = int(seconds * 48000)
            chunk = 1024
            for offset in range(0, n_samples, chunk):
                size = min(chunk, n_samples - offset)
                samples = np.zeros((1, size), dtype=np.float32)
                aframe = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
                aframe.sample_rate = 48000
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)


def test_safe_filename_sanitizes_accents_and_symbols():
    assert (
        reel.safe_filename("Fallos con saque cortado · larga")
        == "fallos-con-saque-cortado-larga.mp4"
    )
    assert reel.safe_filename("../../etc/passwd\r\nfoo") == "etc-passwd-foo.mp4"
    assert reel.safe_filename("!!!") == "jugadas.mp4"


def test_normalize_clips_merges_overlaps_and_caps_duration():
    merged = reel.normalize_clips([(3.0, 4.0), (1.0, 2.0), (1.8, 2.5), (9.5, 12.0)], duration=10.0)
    assert merged == [(1.0, 2.5), (3.0, 4.0), (9.5, 10.0)]

    with pytest.raises(ValueError, match="10 minutos"):
        reel.normalize_clips([(0.0, 601.0)], duration=700.0)

    with pytest.raises(ValueError, match="No hay jugadas"):
        reel.normalize_clips([(10.0, 12.0)], duration=5.0)


@pytest.mark.parametrize("with_audio", [False, True])
def test_build_reel_concatenates_multiple_clips(tmp_path, with_audio):
    src = tmp_path / "match.mp4"
    out = tmp_path / "reel.mp4"
    _make_video(src, seconds=4.0, fps=10, with_audio=with_audio)

    reel.build_reel(src, [(0.2, 1.0), (2.2, 3.2)], out)

    assert out.exists() and out.stat().st_size > 0
    with av.open(str(out)) as container:
        dur = container.duration / 1_000_000
        assert 1.4 <= dur <= 2.3
        assert (len(container.streams.audio) > 0) == with_audio


def test_export_reel_endpoint_streams_mp4_and_validates_input(tmp_path):
    settings = Settings.from_data_dir(tmp_path)
    app = create_app(settings)
    app.state.store.upsert_match(
        MatchSegment(
            id="m1",
            source_id="s1",
            name="Partido prueba",
            start_sec=0,
            end_sec=4,
            duration_sec=4,
            status="ready",
        )
    )
    _make_video(app.state.store.match_video_path("m1"), seconds=4.0, fps=10, with_audio=False)

    with TestClient(app) as client:
        res = client.post(
            "/api/matches/m1/reel",
            json={
                "title": "Saques cortados · fallos",
                "clips": [
                    {"start_sec": 0.2, "end_sec": 1.0},
                    {"start_sec": 2.0, "end_sec": 3.0},
                ],
            },
        )
        assert res.status_code == 200
        assert res.headers["content-type"] == "video/mp4"
        assert 'filename="saques-cortados-fallos.mp4"' in res.headers["content-disposition"]
        assert len(res.content) > 500

        # Invalid bounds rejected with 422; out-of-range clips rejected with 400.
        assert (
            client.post(
                "/api/matches/m1/reel",
                json={"title": "bad", "clips": [{"start_sec": 2.0, "end_sec": 1.0}]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/matches/m1/reel",
                json={"title": "oob", "clips": [{"start_sec": 10.0, "end_sec": 12.0}]},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/matches/missing/reel",
                json={"title": "x", "clips": [{"start_sec": 0.0, "end_sec": 1.0}]},
            ).status_code
            == 404
        )
