import av
import numpy as np
import pytest

from tt_data.pipeline import broadcast


def _make_video(path, *, seconds=6.0, fps=20, width=320, height=180, with_audio=True):
    with av.open(str(path), mode="w") as container:
        vstream = container.add_stream("libx264", rate=fps)
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "yuv420p"
        astream = container.add_stream("aac", rate=48000) if with_audio else None
        for _ in range(int(seconds * fps)):
            img = np.full((height, width, 3), (30, 80, 140), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in vstream.encode(frame):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
        if astream is not None:
            for _ in range(int(seconds * 48000 // 1024)):
                aframe = av.AudioFrame.from_ndarray(
                    np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono"
                )
                aframe.sample_rate = 48000
                for pkt in astream.encode(aframe):
                    container.mux(pkt)
            for pkt in astream.encode():
                container.mux(pkt)


def test_timeline_tracks_points_sets_and_serving_across_sets():
    rallies = [
        # Warm-up ignored
        dict(start=0.5, serve=0.6, end=1.2, set=None, winner="none", serving=None),
        # Set 1: ends 11-9 (just two rallies simulated + games ground truth)
        dict(start=2.0, serve=2.1, end=3.5, set=1, winner="me", serving=True),
        dict(start=5.0, serve=5.1, end=6.2, set=1, winner="rival", serving=False),
        # Set 2: resets points to 0-0, increments set count using games=[11, 9]
        dict(start=10.0, serve=10.1, end=11.5, set=2, winner="rival", serving=False),
    ]
    report = dict(rallies=rallies, games=[[11, 9], [0, 1]])
    clips = broadcast.timeline_of(report, duration=20.0, show_score=True)
    assert len(clips) == 3

    # Rally 1: 0-0 -> 1-0, me serving
    assert clips[0].pre == broadcast.ScoreState(0, 0, 0, 0, True, 1, None)
    assert clips[0].post == broadcast.ScoreState(0, 1, 0, 0, True, 1, "me")

    # Rally 2 (last of set 1): 1-0 -> 1-1, rival serving; games[0]=[11, 9] awards set 1 to me
    assert clips[1].pre == broadcast.ScoreState(0, 1, 0, 0, False, 1, None)
    assert clips[1].post == broadcast.ScoreState(1, 1, 0, 1, False, 1, "rival")

    # Rally 3 (set 2): matches post sets (1-0) cleanly without jumping, points reset 0-0 -> 0-1
    assert clips[2].pre == broadcast.ScoreState(1, 0, 0, 0, False, 2, None)
    assert clips[2].post == broadcast.ScoreState(1, 0, 0, 1, False, 2, "rival")


def test_timeline_without_winners_still_exports_clips_without_scorebug():
    report = dict(
        rallies=[
            dict(start=1.0, serve=1.1, end=2.0, set=1, winner=None, serving=None),
            dict(start=4.0, serve=4.1, end=5.0, set=1, winner=None, serving=None),
        ],
        games=[],
    )
    clips = broadcast.timeline_of(report, duration=10.0, show_score=True)
    assert len(clips) == 2
    assert all(c.pre is None and c.post is None for c in clips)

    with pytest.raises(ValueError, match="jugadas"):
        broadcast.timeline_of(dict(rallies=[], games=[]), duration=10.0)


def test_render_scorebug_and_build_match_video_end_to_end(tmp_path):
    src = tmp_path / "match.mp4"
    dest = tmp_path / "export.mp4"
    _make_video(src, seconds=6.0, with_audio=True)

    # Render both serving states and verify RGBA image differs (serve indicator dot)
    st_me = broadcast.ScoreState(1, 9, 0, 7, True, 2, None)
    st_rv = broadcast.ScoreState(1, 9, 0, 7, False, 2, None)
    img_me = broadcast.render_scorebug(st_me, "Juan", "Rival", video_height=720)
    img_rv = broadcast.render_scorebug(st_rv, "Juan", "Rival", video_height=720)
    assert img_me.mode == "RGBA" and img_me.size == img_rv.size
    assert not np.array_equal(np.asarray(img_me), np.asarray(img_rv))

    report = dict(
        rallies=[
            dict(start=0.5, serve=0.6, end=1.6, set=1, winner="me", serving=True),
            dict(start=3.2, serve=3.3, end=4.4, set=1, winner="rival", serving=False),
        ],
        games=[],
    )
    prog = []
    meta = broadcast.build_match_video(
        src,
        report,
        dest,
        player_name="Juan",
        rival_name="Rival",
        show_score=True,
        progress=lambda p, msg: prog.append((p, msg)),
    )
    assert dest.is_file() and meta["clips"] == 2 and meta["scored"] is True
    assert len(prog) >= 2
    with av.open(str(dest)) as container:
        assert len(container.streams.video) == 1
        assert len(container.streams.audio) == 1
        out_dur = float(container.duration / 1_000_000)
        assert 3.0 < out_dur < 5.8


def test_export_match_endpoints_run_job_and_stream_mp4(tmp_path, monkeypatch):
    import json
    import time

    from fastapi.testclient import TestClient

    from tt_data.config import Settings
    from tt_data.main import create_app
    from tt_data.models import CalibrationConfig, MatchSegment, Point2D
    from tt_data.pipeline import analysis

    app = create_app(Settings.from_data_dir(tmp_path))
    store = app.state.store
    cal = CalibrationConfig(
        frame_time_sec=1.0,
        table_corners=[
            Point2D(x=0.3, y=0.4),
            Point2D(x=0.7, y=0.4),
            Point2D(x=0.8, y=0.7),
            Point2D(x=0.2, y=0.7),
        ],
    )
    match = MatchSegment(
        id="m1",
        source_id="s1",
        name="Jornada 7 · Final",
        start_sec=0.0,
        end_sec=6.0,
        duration_sec=6.0,
        status="ready",
        calibration=cal,
    )
    store.upsert_match(match)
    match_dir = store.match_dir("m1")
    match_dir.mkdir(parents=True, exist_ok=True)
    _make_video(store.match_video_path("m1"), seconds=6.0, with_audio=True)

    fake_data = dict(
        signature="sig",
        bounces=[],
        poses=[],
        trail=[],
        scores=[],
        warnings=[],
        doubts=[],
        sides=["near", "near"],
        strokes=[],
        rallies=[
            dict(start=0.5, serve=0.6, end=1.6, hits=2),
            dict(start=3.2, serve=3.3, end=4.4, hits=2),
        ],
    )
    (match_dir / "points.json").write_text(
        json.dumps(
            dict(
                left="near",
                confirmed=True,
                winners=[
                    dict(time=0.6, winner="me"),
                    dict(time=3.3, winner="rival"),
                ],
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(analysis, "load", lambda *a, **kw: fake_data)

    with TestClient(app) as client:
        assert client.get("/api/matches/m1/export").status_code == 404
        st0 = client.get("/api/matches/m1/export/status").json()
        assert st0["ready"] is False and st0["job"] is None

        started = client.post(
            "/api/matches/m1/export",
            json=dict(player_name="Juan", rival_name="Rival", show_score=True),
        )
        assert started.status_code == 200
        job_id = started.json()["job_id"]

        deadline = time.monotonic() + 20.0
        job = started.json()
        while job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.1)
            job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "completed", job
        assert job["result"]["clips"] == 2
        assert job["result"]["scored"] is True

        st1 = client.get("/api/matches/m1/export/status").json()
        assert st1["ready"] is True and st1["filename"] == "jornada-7-final-partido.mp4"

        dl = client.get("/api/matches/m1/export")
        assert dl.status_code == 200
        assert dl.headers["content-type"] == "video/mp4"
        assert "jornada-7-final-partido.mp4" in dl.headers.get("content-disposition", "")
        assert len(dl.content) > 1000

        # Highlights preview + vertical 9:16 reel export + download
        assert client.get("/api/matches/m1/highlights/download").status_code == 404
        prev = client.get("/api/matches/m1/highlights/preview?top_n=5&only_won=true").json()
        assert len(prev["items"]) == 1 and prev["items"][0]["winner"] == "me"

        h_start = client.post(
            "/api/matches/m1/highlights/export",
            json=dict(
                player_name="Juan",
                rival_name="Rival",
                show_score=True,
                top_n=5,
                only_won=False,
                vertical=True,
            ),
        )
        assert h_start.status_code == 200
        h_job = h_start.json()
        deadline = time.monotonic() + 25.0
        while h_job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.1)
            h_job = client.get(f"/api/jobs/{h_job['job_id']}").json()
        assert h_job["status"] == "completed", h_job
        assert h_job["result"]["vertical"] is True
        assert h_job["result"]["clips"] == 2

        h_st = client.get("/api/matches/m1/highlights/status").json()
        assert h_st["ready"] is True and h_st["filename"] == "jornada-7-final-reel.mp4"

        h_dl = client.get("/api/matches/m1/highlights/download")
        assert h_dl.status_code == 200 and h_dl.headers["content-type"] == "video/mp4"
        assert "jornada-7-final-reel.mp4" in h_dl.headers.get("content-disposition", "")
        # Verify vertical 1080x1920 dimensions in the generated MP4
        reel_file = store.match_dir("m1") / "highlights.mp4"
        with av.open(str(reel_file)) as container:
            v = container.streams.video[0].codec_context
            assert (v.width, v.height) == (1080, 1920)


def test_rank_best_rallies_prefers_long_fast_topspin_clutch_rallies():
    rallies = [
        # Rally 0: quick 2-shot serve miss won by me
        dict(start=1.0, serve=1.1, end=2.0, set=1, winner="me", serving=True, strokes=2),
        # Rally 1: epic 10-shot fast topspin rally won by me
        dict(start=10.0, serve=10.1, end=18.5, set=5, winner="me", serving=False, strokes=10),
        # Rally 2: 6-shot rally lost by me
        dict(start=25.0, serve=25.1, end=30.0, set=5, winner="rival", serving=True, strokes=6),
        # Rally 3: medium 5-shot rally won by me
        dict(start=40.0, serve=40.1, end=44.5, set=1, winner="me", serving=True, strokes=5),
    ]
    shots = [
        dict(rally=1, mine=True, kind="forehand", ends="in", spin="top", speed=88),
        dict(rally=1, mine=False, kind="backhand", ends="in", spin="top", speed=72),
        dict(rally=1, mine=True, kind="forehand", ends="in", spin="top", speed=92),
    ]
    rep = dict(rallies=rallies, games=[], shots=shots)
    top_won = broadcast.rank_best_rallies(rep, top_n=2, only_won=True)
    assert [it["rally"] for it in top_won] == [1, 3]
    assert top_won[0]["max_speed"] == 92 and top_won[0]["topspins"] == 3

    top_all = broadcast.rank_best_rallies(rep, top_n=3, only_won=False)
    assert [it["rally"] for it in top_all] == [1, 2, 3]

    # When no rallies are won by 'me', only_won=True degrades cleanly to all played rallies.
    no_wins = dict(
        rallies=[
            dict(start=1.0, serve=1.1, end=3.0, set=1, winner="rival", serving=True, strokes=4),
            dict(start=6.0, serve=6.1, end=10.0, set=1, winner=None, serving=False, strokes=7),
        ],
        games=[],
    )
    fallback = broadcast.rank_best_rallies(no_wins, top_n=5, only_won=True)
    assert [it["rally"] for it in fallback] == [1, 0]
