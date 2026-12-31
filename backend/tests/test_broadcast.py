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
        trail=[
            dict(time=0.60, track=[[0.30, 0.50], [0.35, 0.48], [0.40, 0.46]]),
            dict(time=0.70, track=[[0.35, 0.48], [0.45, 0.45], [0.50, 0.44]]),
            dict(time=0.80, track=[[0.45, 0.45], [0.55, 0.46], [0.60, 0.48]]),
        ],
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
                show_trail=True,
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
        assert h_job["result"]["trail"] is True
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


def test_overlay_draw_trail_and_telemetry_pill():
    from tt_data.pipeline import overlay

    raw_trail = [
        dict(time=1.00, track=[[0.30, 0.50], [0.35, 0.48], [0.40, 0.46]]),
        dict(time=1.08, track=[[0.35, 0.48], [0.45, 0.45], [0.50, 0.44]]),
        dict(time=1.16, track=[[0.45, 0.45], [0.58, 0.46], [0.64, 0.48]]),
    ]
    rep = dict(
        rallies=[dict(start=0.9, serve=1.0, end=2.2, set=1, winner="me", serving=True)],
        shots=[
            dict(rally=0, time=1.02, mine=True, speed=78, spin="top"),
            dict(rally=0, time=1.60, mine=False, speed=54, spin="back"),
        ],
    )
    ovs = overlay.build_rally_overlays(rep, raw_trail=raw_trail, width=640, height=360)
    assert 0 in ovs
    ov = ovs[0]

    # Active shot telemetry window
    s1 = overlay.active_shot_at(ov, 1.15)
    assert s1 is not None and s1["speed"] == 78 and s1["spin"] == "top"
    s2 = overlay.active_shot_at(ov, 1.70)
    assert s2 is not None and s2["speed"] == 54 and s2["spin"] == "back"
    assert overlay.active_shot_at(ov, 3.50) is None

    # Drawing trail modifies pixels along the path
    frame = np.full((360, 640, 3), (30, 40, 50), dtype=np.uint8)
    before = frame.copy()
    overlay.draw_ball_trail(frame, ov, 1.18)
    assert int(np.count_nonzero(frame != before)) > 200

    # Telemetry pill RGBA renders differently for topspin vs backspin
    pill_top = overlay.render_telemetry_pill(78, "top", True, video_height=720)
    pill_back = overlay.render_telemetry_pill(54, "back", False, video_height=720)
    pill_spd = overlay.render_telemetry_pill(66, None, True, video_height=720)
    assert pill_top.ndim == 3 and pill_top.shape[2] == 4
    assert pill_back.ndim == 3 and pill_back.shape[2] == 4
    assert pill_spd.shape[1] < pill_top.shape[1]

    # Vertical 9:16 canvas output shape
    canvas = overlay.make_vertical_canvas(frame, 1080, 608)
    assert canvas.shape == (1920, 1080, 3) and canvas.dtype == np.uint8


def test_build_highlights_with_trail_16x9_and_9x16(tmp_path):
    from tt_data.pipeline import overlay

    src = tmp_path / "match.mp4"
    _make_video(src, seconds=5.0, fps=20, width=320, height=180, with_audio=True)

    raw_trail = [
        dict(
            time=round(0.6 + i * 0.05, 3),
            track=[
                [0.2 + i * 0.02, 0.5],
                [0.22 + i * 0.02, 0.45 - 0.01 * (i % 4)],
                [0.24 + i * 0.02, 0.44],
            ],
        )
        for i in range(20)
    ]
    rep = dict(
        rallies=[
            dict(start=0.5, serve=0.6, end=1.8, set=1, winner="me", serving=True, strokes=5),
            dict(start=2.8, serve=2.9, end=4.0, set=1, winner="rival", serving=False, strokes=4),
        ],
        games=[],
        shots=[
            dict(rally=0, time=0.75, mine=True, speed=84, spin="top", kind="forehand", ends="in"),
            dict(rally=0, time=1.20, mine=False, speed=62, spin="back", kind="backhand", ends="in"),
        ],
    )
    ovs = overlay.build_rally_overlays(rep, raw_trail=raw_trail, width=320, height=180)

    out_16x9 = tmp_path / "reel_16x9.mp4"
    meta_16 = broadcast.build_highlights_video(
        src,
        rep,
        out_16x9,
        top_n=2,
        only_won=False,
        vertical=False,
        show_trail=True,
        overlays=ovs,
    )
    assert out_16x9.is_file() and meta_16["trail"] is True and meta_16["clips"] == 2
    with av.open(str(out_16x9)) as container:
        v = container.streams.video[0].codec_context
        assert (v.width, v.height) == (320, 180)
        assert len(container.streams.audio) == 1
        # Verify mid-clip frame actually has non-uniform overlay pixels (trail + pill + scorebug)
        frames = [f.to_ndarray(format="bgr24") for f in container.decode(video=0)]
        assert len(frames) >= 20
        mid = frames[len(frames) // 4]
        assert float(mid.std()) > 10.0

    out_9x16 = tmp_path / "reel_9x16.mp4"
    meta_9 = broadcast.build_highlights_video(
        src,
        rep,
        out_9x16,
        top_n=1,
        only_won=True,
        vertical=True,
        show_trail=True,
        overlays=ovs,
    )
    assert out_9x16.is_file() and meta_9["trail"] is True and meta_9["vertical"] is True
    with av.open(str(out_9x16)) as container:
        v = container.streams.video[0].codec_context
        assert (v.width, v.height) == (1080, 1920)
        assert len(container.streams.audio) == 1


def test_overlay_3d_story_projection_skips_wrong_segments_and_behind_camera():
    from tt_data.pipeline import overlay

    # Simple pinhole camera looking along +Z from (0, 0, -400), focal=600, centre=(320, 180)
    cam_desc = dict(
        rotation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation=[0.0, 0.0, 400.0],
        focal=600.0,
        centre=[320.0, 180.0],
        bend=0.0,
    )
    tale = dict(
        cost=1.0,
        nodes=[
            dict(
                kind="hit",
                event="hit",
                side="near",
                guessed=False,
                stand=None,
                at=[-60.0, -20.0, 0.0],
                time=1.0,
            ),
            dict(
                kind="bounce",
                event="bounce",
                side="far",
                guessed=False,
                stand=None,
                at=[40.0, 10.0, 0.0],
                time=1.5,
            ),
            # Segment 1->2 marked "wrong"
            dict(
                kind="hit",
                event="hit",
                side="far",
                guessed=False,
                stand=None,
                at=[90.0, 30.0, 0.0],
                time=2.0,
            ),
            # Bounce placed behind camera (cam_z = -500 + 400 = -100 <= 5.0) must be filtered out
            dict(
                kind="bounce",
                event="bounce",
                side="near",
                guessed=False,
                stand=None,
                at=[0.0, 0.0, -500.0],
                time=2.5,
            ),
        ],
        pushes=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        checks=["seen", "wrong", "seen"],
        seen=[],
        errors=[],
    )
    told = dict(camera=cam_desc, rallies=[dict(far=tale)])
    rep = dict(
        rallies=[dict(start=0.9, serve=1.0, end=2.6, set=1, winner="me", serving=True)],
        shots=[dict(rally=0, time=1.0, mine=True, speed=72, spin="top")],
    )
    ovs = overlay.build_rally_overlays(rep, told=told, sides=["near"], width=640, height=360)
    ov = ovs[0]

    # Segment 0 (1.0..1.5) and segment 2 (2.0..2.5) kept; "wrong" segment (1.5..2.0) skipped.
    assert ov.good_segments == ((1.0, 1.5), (2.0, 2.5))
    # Only the in-front bounce at t=1.5 is kept; the behind-camera bounce at t=2.5 is dropped.
    assert len(ov.bounces) == 1
    assert ov.bounces[0][0] == pytest.approx(1.5)

    # At t=1.55, trail + bounce impact ring both draw onto the frame.
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    overlay.draw_ball_trail(frame, ov, 1.55)
    assert int(np.count_nonzero(frame)) > 150

    # At t=1.95 (inside "wrong" segment, > TRAIL_SEC after 1.5), nothing should be drawn.
    frame_wrong = np.zeros((360, 640, 3), dtype=np.uint8)
    overlay.draw_ball_trail(frame_wrong, ov, 1.95)
    assert int(np.count_nonzero(frame_wrong)) == 0


def test_scene3d_bullet_time_plan_render_and_export(tmp_path, monkeypatch):
    import json
    import wave

    from tt_data.pipeline import scene3d

    src = tmp_path / "match.mp4"
    _make_video(src, seconds=6.0, fps=20, width=320, height=180, with_audio=True)

    scenes_dir = tmp_path / "scenes"
    scenes_dir.mkdir()
    fps = 20.0
    n_ball = int(4.0 * fps)
    ball = [
        [
            76.0 + 20.0 * np.sin(i / 6.0),
            30.0 + (i / n_ball) * 210.0,
            22.0 + 18.0 * abs(np.sin(i / 5.0)),
        ]
        for i in range(n_ball)
    ]
    sc = dict(
        fps=fps,
        start=0.5,
        end=4.5,
        me="near",
        quality="good",
        camera=dict(position=[320.0, 760.0, 130.0], forward=[-0.32, -0.93, -0.14], fov=40.0),
        ball=ball,
        events=[
            dict(kind="hit", side="near", time=1.2, at=[76.0, 260.0, 20.0]),
            dict(kind="bounce", side="far", time=1.6, at=[76.0, 60.0, 2.0]),
            dict(kind="hit", side="near", time=2.4, at=[82.0, 250.0, 24.0]),
            dict(kind="bounce", side="far", time=2.8, at=[70.0, 50.0, 2.0]),
        ],
        flights=["seen", "seen", "seen", "seen"],
        players={},
    )
    (scenes_dir / "0.json").write_text(json.dumps(sc), encoding="utf-8")

    # Orbit starts & ends at exact real camera pose
    p0, f0, fov0 = scene3d.orbit_camera_pose(sc["camera"], 0.0)
    p1, f1, fov1 = scene3d.orbit_camera_pose(sc["camera"], 1.0)
    assert np.allclose(p0, p1, atol=1e-4)
    assert np.allclose(f0, f1, atol=1e-4)
    assert fov0 == pytest.approx(fov1)

    # Synthesized audio bed is valid 48 kHz stereo WAV
    wav_path = tmp_path / "bt.wav"
    scene3d.write_bullet_time_audio(wav_path, 1.5)
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 48000 and wf.getnframes() == 72000

    # End-to-end highlights export with 3D Bullet-Time (without bodies.json -> table + ball 3D)
    rep = dict(
        rallies=[
            dict(start=0.6, serve=0.7, end=4.2, set=1, winner="me", serving=True, strokes=8),
        ],
        games=[],
        shots=[
            dict(rally=0, time=2.4, mine=True, speed=78, spin="top", kind="forehand", ends="in")
        ],
    )
    dest = tmp_path / "reel_3d.mp4"
    meta = broadcast.build_highlights_video(
        src,
        rep,
        dest,
        top_n=1,
        only_won=True,
        vertical=False,
        show_trail=False,
        show_3d=True,
        scenes_dir=scenes_dir,
    )
    assert dest.is_file() and meta["has_3d"] is True and meta["clips"] == 1
    with av.open(str(dest)) as container:
        assert len(container.streams.video) == 1
        assert len(container.streams.audio) == 1
        v_s = container.streams.video[0]
        a_s = container.streams.audio[0]
        out_dur = float(container.duration / 1_000_000)
        # Normal clip (~4.9s) + ~3.1s Bullet-Time - ~0.3s slow-mo span ≈ 7.5s
        assert out_dur > 6.5
        if v_s.duration and v_s.time_base and a_s.duration and a_s.time_base:
            v_sec = float(v_s.duration * v_s.time_base)
            a_sec = float(a_s.duration * a_s.time_base)
            assert abs(v_sec - a_sec) < 0.25

    # Without scenes_dir, show_3d=True degrades cleanly to has_3d=False
    dest_no3d = tmp_path / "reel_no3d.mp4"
    meta_no3d = broadcast.build_highlights_video(
        src,
        rep,
        dest_no3d,
        top_n=1,
        only_won=True,
        show_trail=False,
        show_3d=True,
        scenes_dir=None,
    )
    assert dest_no3d.is_file() and meta_no3d["has_3d"] is False

    # Exercise decode_body + skin_body with a minimal 2-bone body mesh
    import base64

    verts_u16 = np.array([[0, 0, 0], [32768, 0, 0], [0, 32768, 0]], dtype=np.uint16)
    faces_u16 = np.array([[0, 1, 2]], dtype=np.uint16)
    bones_u8 = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.uint8)
    weights_u8 = np.array([[255, 0, 0, 0], [255, 0, 0, 0], [255, 0, 0, 0]], dtype=np.uint8)
    cloth_u8 = np.array([1, 1, 1], dtype=np.uint8)
    raw_body = dict(
        vertices=base64.b64encode(verts_u16.tobytes()).decode(),
        origin=[0.0, 0.0, 0.0],
        size=100.0,
        faces=base64.b64encode(faces_u16.tobytes()).decode(),
        bones=base64.b64encode(bones_u8.tobytes()).decode(),
        weights=base64.b64encode(weights_u8.tobytes()).decode(),
        cloth=base64.b64encode(cloth_u8.tobytes()).decode(),
        parents=[-1, 0],
        offsets=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        hand=1,
        head=1,
        racket=dict(at=[5.0, 0.0, 0.0], grip=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0]),
    )
    bm = scene3d.decode_body(raw_body, scene3d.SHIRT_ME_RGB)
    mv = dict(
        root=[[76.0, 0.0, 300.0], [76.0, 0.0, 300.0]],
        turns=[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]] * 2,
    )
    posed_v, posed_rk = scene3d.skin_body(bm, mv, 0.5)
    assert posed_v.shape == (3, 3) and posed_rk.shape[1] == 3
    assert np.allclose(posed_v[0], [76.0, 0.0, 300.0], atol=1e-3)

    sc["players"]["near"] = mv
    monkeypatch.setattr(scene3d, "load_bodies", lambda _: {"me": bm})
    args = (scenes_dir, [0], {0: (0.5, 4.5)}, {})
    clean = scene3d.pick_bullet_time_plan(*args, style="ball")
    full = scene3d.pick_bullet_time_plan(*args, camera_mode="follow")
    assert clean.bodies is None and clean.style == "ball"
    assert full.bodies["me"] is bm and full.camera_mode == "follow"
    bg = scene3d.make_studio_backdrop(640, 360)
    pose = scene3d.orbit_camera_pose(sc["camera"], 0.5)
    ball = scene3d.render_3d_frame(sc, clean.bodies, 1.7, *pose, 640, 360, bg, show_speed=True)
    players = scene3d.render_3d_frame(sc, full.bodies, 1.7, *pose, 640, 360, bg, show_speed=True)
    assert np.any(ball != players)
    assert np.any(ball != bg)


@pytest.mark.parametrize("w,h", [(320, 180), (180, 320)])
def test_video_backdrop_and_follow(w, h):
    from tt_data.pipeline import scene3d

    source = np.full((180, 320, 3), 200, np.uint8)
    bg = scene3d.make_video_backdrop(source, w, h)
    assert bg.shape == (h, w, 3)
    assert bg[0, 0].mean() < bg[h // 2, w // 2].mean() < 90
    cam = dict(position=[320, 760, 130], forward=[-0.32, -0.93, -0.14], fov=40)
    sc = dict(start=0, fps=30, ball=[[76, 100 + i * 5, 25] for i in range(20)])
    opts = dict(camera_mode="follow", scene=sc, aspect=w / h)
    for u in (0, 1):
        pos, fwd, fov = scene3d.orbit_camera_pose(cam, u, **opts)
        assert np.allclose(pos, [320, 130, 760])
        assert fov == 40
    pose = scene3d.orbit_camera_pose(cam, 0.5, t_scene=0.25, **opts)
    assert 32 <= pose[2] <= 36
    assert pose[0][2] > scene3d.orbit_camera_pose(cam, 0.5, t_scene=0, **opts)[0][2]
    frame = scene3d.render_3d_frame(sc, None, 0.25, *pose, w, h, bg)
    assert frame[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10].max() == 255


@pytest.mark.parametrize("vertical,slow,audio", [(False, False, True), (True, True, True),
                                                 (False, False, False)])
def test_full_3d_rally(tmp_path, vertical, slow, audio):
    import json

    from tt_data.pipeline import scene3d

    source = tmp_path / "source.mp4"
    _make_video(source, seconds=1, with_audio=audio)
    dest = tmp_path / broadcast.rally_3d_filename("Ángel", 0, vertical=vertical)
    assert dest.name == "angel-jugada-1-3d" + ("-reel.mp4" if vertical else ".mp4")
    with pytest.raises(ValueError, match="Esa jugada no está en 3D"):
        broadcast.build_3d_rally_video(source, tmp_path, 0, dest)
    sc = dict(
        start=0.2,
        end=0.6,
        fps=30,
        camera={"fov": 40},
        ball=[[76, 17 + 20 * i, 28] for i in range(13)],
        events=[dict(kind="hit", time=0.2, at=[76, 17, 28])],
    )
    (tmp_path / "0.json").write_text(json.dumps(sc))
    w, h = (180, 320) if vertical else (320, 180)
    bg = scene3d.make_studio_backdrop(w, h)
    for mode in ("wide", "follow", "cinematic"):
        pose = scene3d.full_rally_camera_pose(sc, 0.4, camera_mode=mode, aspect=w / h)
        assert np.linalg.norm(pose[1]) == pytest.approx(1)
        assert pose[2] == pytest.approx(40 if mode == "wide" else 34)
        args = (sc, None, 0.4, *pose, w, h, bg)
        plain = scene3d.render_3d_frame(*args)
        speed = scene3d.render_3d_frame(*args, show_speed=True)
        assert np.count_nonzero(speed != plain) > 500
    meta = broadcast.build_3d_rally_video(
        source, tmp_path, 0, dest, vertical=vertical, slow_mo=slow
    )
    assert meta["size_bytes"] == dest.stat().st_size > 0
    with av.open(str(dest)) as video:
        stream = video.streams.video[0]
        assert (stream.codec_context.width, stream.codec_context.height) == (w * 6, h * 6)
        duration = 0.4 / (0.55 if slow else 1)
        assert stream.frames / 30 == pytest.approx(duration, abs=0.034)
        assert bool(video.streams.audio) == audio
        if audio:
            sound = video.streams.audio[0]
            assert float(sound.duration * sound.time_base) == pytest.approx(duration, abs=0.08)


def test_export_3d_rally_http_endpoint(tmp_path):
    import json

    from fastapi.testclient import TestClient

    from tt_data.config import Settings
    from tt_data.main import create_app
    from tt_data.models import MatchSegment

    settings = Settings.from_data_dir(tmp_path)
    app = create_app(settings)
    store = app.state.store
    store.upsert_match(
        MatchSegment(
            id="m3d",
            source_id="s",
            name="Liga Jornada 7",
            start_sec=0.0,
            end_sec=1.0,
            duration_sec=1.0,
            status="ready",
        )
    )
    _make_video(store.match_video_path("m3d"), seconds=1.0, with_audio=True)
    scenes_dir = store.match_dir("m3d") / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    sc = dict(
        start=0.2,
        end=0.6,
        fps=30.0,
        camera=dict(position=[76.0, 500.0, 140.0], forward=[0.0, -0.95, -0.3], fov=40.0),
        ball=[[76.0, 20.0 + 18.0 * i, 26.0] for i in range(13)],
        events=[dict(kind="hit", time=0.2, at=[76.0, 20.0, 26.0])],
    )
    (scenes_dir / "plan.json").write_text(
        json.dumps(dict(rallies=[dict(rally=0, scene=sc)])), encoding="utf-8"
    )

    with TestClient(app) as client:
        r_ok = client.post(
            "/api/matches/m3d/scenes/0/export",
            json=dict(vertical=True, camera_mode="cinematic", show_speed=True),
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["content-type"] == "video/mp4"
        assert "liga-jornada-7-jugada-1-3d-reel.mp4" in r_ok.headers.get("content-disposition", "")
        assert len(r_ok.content) > 5_000

        r_404 = client.post(
            "/api/matches/m3d/scenes/99/export",
            json=dict(vertical=False, camera_mode="wide", show_speed=True),
        )
        assert r_404.status_code == 404
