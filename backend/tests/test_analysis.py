import json
import sys
import time

import pytest
from fastapi.testclient import TestClient

from tt_data import worker
from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.models import CalibrationConfig, MatchSegment, Point2D
from tt_data.pipeline import analysis, spin

CONFIG = (((0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)), (), True)


def bounce(t, x, y):
    return dict(time=t, x=x, y=y, track=[[0, 0]] * 3)


def test_rallies_skip_dribbles_and_dead_time():
    dribble = [bounce(8 + i / 2, 76, 20) for i in range(4)]
    point = [bounce(10, 76, 25), bounce(10.4, 80, 200), bounce(11.2, 70, 50)]
    lone = [bounce(20, 76, 20)]
    trail = [dict(time=9.6 + i / 10) for i in range(20)]
    (rally,) = analysis.rallies(dribble + point + lone, trail)
    assert rally["serve"] == 10
    assert rally["start"] == 9 and 12.2 <= rally["end"] <= 13.7
    assert rally["hits"] == 3


def test_consecutive_rallies_do_not_overlap():
    first = [bounce(10, 76, 25), bounce(10.5, 76, 200)]
    second = [bounce(12.6, 76, 25), bounce(13, 76, 200)]
    a, b = analysis.rallies(first + second, [])
    assert a["end"] <= b["start"] <= b["serve"]


def test_window_keeps_the_score_already_on_display():
    scores = [dict(time=t, left=t, right=0) for t in (1, 4, 7, 12)]
    data = dict(poses=[], trail=[], bounces=[], scores=scores, strokes=[], warnings=[])
    assert [s["time"] for s in analysis.window(data, 5)["scores"]] == [4, 7]
    assert [s["time"] for s in analysis.window(data, 0)["scores"]] == [1, 4]


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    """A ready, calibrated match whose detectors are replaced by a counter."""
    settings = Settings.from_data_dir(tmp_path)
    app = create_app(settings)
    app.state.store.upsert_match(
        MatchSegment(
            id="m1", source_id="s", name="m", start_sec=0, end_sec=9, duration_sec=9, status="ready"
        )
    )
    corners = [Point2D(x=x, y=y) for x, y in CONFIG[0]]
    app.state.store.set_match_calibration(
        "m1", CalibrationConfig(frame_time_sec=0, table_corners=corners)
    )
    app.state.store.match_video_path("m1").write_bytes(b"video")
    calls = []

    def compute(path, weights, config, duration, progress):
        calls.append(config)
        progress(0.5)
        return dict(
            poses=[], trail=[], bounces=[bounce(6, 1, 2)], scores=[], rallies=[1], warnings=[]
        )

    def derive(*args):
        stroke = dict(time=6.2, rally=0, mine=True, kind="serve", sure=True)
        return dict(bounces=[bounce(6, 1, 2)], strokes=[stroke])

    monkeypatch.setattr(analysis, "compute", compute)
    monkeypatch.setattr(analysis.strokes, "derive", derive)
    return app, calls


def ready(client):
    for _ in range(100):
        body = client.post("/api/matches/m1/analysis").json()
        if body["job"] is None:
            return body
        time.sleep(0.02)
    raise AssertionError("sin terminar")


def test_analysis_runs_once_and_is_redone_after_moving_the_table(setup):
    app, calls = setup
    with TestClient(app) as client:  # start-up queues the pending match on its own
        assert ready(client)["rallies"] == [1]
        block = client.get("/api/matches/m1/playback?block=1").json()
        assert [b["time"] for b in block["bounces"]] == [6]
        assert ready(client) and len(calls) == 1
        cfg = app.state.store.get_match("m1").calibration
        cfg.table_corners = cfg.table_corners[1:] + cfg.table_corners[:1]
        app.state.store.set_match_calibration("m1", cfg)
        assert client.get("/api/matches/m1/playback?block=1").status_code == 409
        ready(client)
        assert len(calls) == 2


def test_new_scoreboard_reader_only_repeats_the_scores(tmp_path, monkeypatch):
    video, dest = tmp_path / "v.mp4", tmp_path / "analysis.json"
    video.touch()
    config = [CONFIG[0], [[0, 0]], True]
    old = dict(signature=analysis.signature(video, config), trail=[7], scores=[], warnings=[])
    dest.write_text(json.dumps(old))
    monkeypatch.setattr(analysis, "compute", lambda *a: pytest.fail("repite todo"))
    monkeypatch.setattr(analysis.scoreboard, "scan", lambda *a: ["leído"])
    monkeypatch.setattr(analysis.strokes, "derive", lambda *a: dict(strokes=[]))
    assert analysis.load(video, dest, config) is None
    analysis.run(video, dest, None, config, 9, lambda value: None)
    data = analysis.load(video, dest, config)
    assert data["scores"] == ["leído"] and data["trail"] == [7]


def test_partial_results_are_never_stored(tmp_path, monkeypatch):
    video, dest = tmp_path / "v.mp4", tmp_path / "analysis.json"
    video.touch()

    def compute(*args):
        raise analysis.Cancelled("no")

    monkeypatch.setattr(analysis, "compute", compute)
    with pytest.raises(analysis.Cancelled):
        analysis.run(video, dest, None, CONFIG, 9, None)
    assert analysis.load(video, dest, CONFIG) is None
    dest.write_text(json.dumps({"signature": "otra"}))
    assert analysis.load(video, dest, CONFIG) is None


def test_stroke_corrections_survive_and_reach_playback(setup):
    app, _ = setup
    with TestClient(app) as client:
        ready(client)
        url = "/api/matches/m1/strokes"
        assert client.get(url).json()[0]["label"] is None
        label = dict(time=6.2, kind="forehand", mine=False)
        assert client.put(url + "/label", json=label).status_code == 204
        assert client.put(url + "/label", json=dict(label, kind="smash")).status_code == 422
        assert client.get(url).json()[0]["label"] == label
        block = client.get("/api/matches/m1/playback?block=1").json()
        assert block["strokes"][0]["label"] == label
        assert client.delete(url + "/label?t=6.2").status_code == 204
        assert client.get(url).json()[0]["label"] is None
        block = client.get("/api/matches/m1/playback?block=1").json()
        assert block["strokes"][0]["label"] is None
        # Deleting a timestamp without a saved label is a clean 204 no-op,
        # and deleting one label leaves another > SAME_STROKE away intact.
        other = dict(time=8.0, kind="backhand", mine=True)
        assert client.put(url + "/label", json=label).status_code == 204
        assert client.put(url + "/label", json=other).status_code == 204
        assert client.delete(url + "/label?t=1.0").status_code == 204
        assert client.delete(url + "/label?t=6.2").status_code == 204
        dest = app.state.store.match_video_path("m1").with_name("analysis.json")
        assert analysis.read_labels(dest) == [other]


def test_report_keeps_the_answers_of_the_user(setup, monkeypatch):
    app, _ = setup
    rally = dict(start=5, serve=6, end=8, hits=2)
    stroke = dict(time=6.2, rally=0, mine=True, kind="serve", sure=True)
    monkeypatch.setattr(
        analysis.strokes, "derive", lambda *_: dict(bounces=[], strokes=[stroke], sides=["near"])
    )
    compute = analysis.compute
    monkeypatch.setattr(analysis, "compute", lambda *a: compute(*a) | dict(rallies=[rally]))
    with TestClient(app) as client:
        url = "/api/matches/m1/report"
        ready(client)
        body = client.get(url).json()
        assert (body["left"], body["confirmed"], body["rallies"][0]["winner"]) == (
            "far",
            False,
            None,
        )
        answer = client.put(url + "/winner", json=dict(time=6, winner="rival")).json()
        assert answer["rallies"][0]["winner"] == "rival"
        assert client.put(url + "/winner", json=dict(time=6, winner="x")).status_code == 422
        strokes_url = "/api/matches/m1/strokes"
        assert client.get(strokes_url).json()[0]["counted"] is True
        client.put(url + "/winner", json=dict(time=6, winner="none"))
        assert client.get(strokes_url).json()[0]["counted"] is False
        client.put(url + "/winner", json=dict(time=6, winner="rival"))
        assert client.put(url + "/side", json=dict(left="near")).json()["confirmed"] is True
        assert client.get(url).json()["rallies"][0]["winner"] == "rival"


@pytest.fixture()
def fake_bodies(setup, tmp_path, monkeypatch):
    """The two processes of the 3D, replaced by one that only writes their files."""
    app, _ = setup
    (tmp_path / "tools" / "bodies").mkdir(parents=True)
    (tmp_path / "tools" / "bodies" / "ready").touch()
    monkeypatch.setattr(analysis, "compute", lambda *_: dict(EMPTY, rallies=RALLIES))
    asked = []

    def write(folder, files):
        code = f"""if True:
            import json, pathlib
            folder = pathlib.Path({str(folder)!r})
            folder.mkdir(exist_ok=True)
            for name, value in {files!r}.items():
                (folder / name).write_text(json.dumps(value))
        """
        return [sys.executable, "-c", code]

    def planner(folder, config):
        qualities = ["good", "none", "doubtful", "good"]
        rallies = [dict(rally=i, quality=q) for i, q in enumerate(qualities)]
        index = dict(signature=config["signature"], rallies=rallies, gaps=[dict(rally=1000)])
        index["spins"] = dict(version=spin.VERSION, strokes=[SPIN])
        return write(folder, {"index.json": index})

    def bodies(_home, folder, rallies):
        asked.append(rallies)
        return write(folder, {"bodies.json": {}} | {f"{n}.json": dict(fps=30) for n in rallies})

    def teller(folder, config):
        return write(folder, {"story.json": dict(signature=config["story"], rallies=[])})

    monkeypatch.setattr(worker, "teller", teller)
    monkeypatch.setattr(worker, "planner", planner)
    monkeypatch.setattr(worker, "bodies", bodies)
    return app, asked


EMPTY = dict(poses=[], trail=[], bounces=[], scores=[], warnings=[])
SPIN = dict(rally=0, time=1.5, mine=True, spin="top")
RALLIES = [dict(serve=t, start=t, end=t + 1) for t in (1, 3, 5, 7)]


def wait_for_scenes(client):
    for _ in range(200):
        found = client.get("/api/matches/m1/scenes").json()
        if found["state"] == "done":
            return found
        time.sleep(0.05)
    raise AssertionError(found)


def test_scenes_follow_the_analysis_on_their_own(fake_bodies):
    app, asked = fake_bodies
    with TestClient(app) as client:
        found = wait_for_scenes(client)
        assert found["ready"] == [0, 2, 3, 1000] and found["pending"] == 0
        assert found["spins"] == [SPIN]
        assert client.get("/api/matches/m1/scenes/2").json() == {"fps": 30}
        assert client.get("/api/matches/m1/scenes/bodies").json() == {}
        assert client.get("/api/matches/m1/scenes/1").status_code == 404
        client.post("/api/matches/m1/analysis")  # nothing left to do
    assert asked == [[0, 2, 3, 1000]]


def test_what_is_not_a_point_goes_last(fake_bodies):
    app, asked = fake_bodies
    dest = app.state.store.match_video_path("m1").with_name("analysis.json")
    analysis.save_winner(dest, "far", 5, "none")
    with TestClient(app) as client:
        found = wait_for_scenes(client)
    assert [r["point"] for r in found["rallies"]] == [True, True, False, True]
    assert asked == [[0, 3, 1000, 2]]


def test_the_numbers_of_every_match_go_before_any_3d(fake_bodies, monkeypatch):
    app, _ = fake_bodies
    store, order = app.state.store, []
    store.upsert_match(store.get_match("m1").model_copy(update={"id": "m2"}))
    store.match_video_path("m2").parent.mkdir(parents=True, exist_ok=True)
    store.match_video_path("m2").write_bytes(b"video")
    teller, planner = worker.teller, worker.planner

    def slow_teller(folder, config):
        order.append(("numbers", folder.name))
        command = teller(folder, config)
        return [*command[:-1], "import time; time.sleep(0.5)\n" + command[-1]]

    def seen_planner(folder, config):
        order.append(("3d", folder.parent.name))
        return planner(folder, config)

    monkeypatch.setattr(worker, "teller", slow_teller)
    monkeypatch.setattr(worker, "planner", seen_planner)
    with TestClient(app) as client:
        for match in ("m1", "m2"):
            for _ in range(400):
                if client.get(f"/api/matches/{match}/scenes").json()["state"] == "done":
                    break
                time.sleep(0.05)
    kinds = [kind for kind, _ in order]
    assert kinds == ["numbers", "numbers", "3d", "3d"]
    assert {match for _, match in order} == {"m1", "m2"}


def test_rackets_are_corrected_once_everything_can_be_watched(fake_bodies, tmp_path, monkeypatch):
    app, asked = fake_bodies
    (tmp_path / "tools" / "rackets").mkdir()
    (tmp_path / "tools" / "rackets" / "ready").touch()

    def rackets(_bodies, _home, folder, rallies):
        asked.append(("rackets", rallies))
        code = "import pathlib, sys\nfor file in sys.argv[1:]: pathlib.Path(file).touch()"
        return [sys.executable, "-c", code, *(str(folder / f"{n}.racket") for n in rallies)]

    monkeypatch.setattr(worker, "rackets", rackets)
    with TestClient(app) as client:
        found = wait_for_scenes(client)
        client.post("/api/matches/m1/analysis")  # nothing left to do
        assert wait_for_scenes(client)["ready"] == found["ready"] == [0, 2, 3, 1000]
    assert asked == [[0, 2, 3, 1000], ("rackets", [0, 2, 3])]


def test_scenes_need_the_body_model(setup):
    app, _ = setup
    with TestClient(app) as client:
        while client.post("/api/matches/m1/analysis").json()["job"]:
            time.sleep(0.05)
        found = client.get("/api/matches/m1/scenes").json()
    assert found["state"] == "missing" and found["ready"] == []


def test_saving_the_table_starts_the_analysis(setup):
    app, calls = setup
    with TestClient(app) as client:
        while client.post("/api/matches/m1/analysis").json()["job"]:
            time.sleep(0.05)
        calls.clear()
        corners = [dict(x=x + 0.01, y=y) for x, y in CONFIG[0]]
        body = dict(frame_time_sec=0, table_corners=corners)
        assert client.put("/api/matches/m1/calibration", json=body).status_code == 200
        for _ in range(100):
            if calls:
                break
            time.sleep(0.05)
    assert len(calls) == 1


def test_report_is_cached_until_data_changes(setup, monkeypatch):
    from tt_data.pipeline import report as report_mod

    app, _ = setup
    rally = dict(start=5, serve=6, end=8, hits=2)
    stroke = dict(time=6.2, rally=0, mine=True, kind="serve", sure=True)
    monkeypatch.setattr(
        analysis.strokes, "derive", lambda *_: dict(bounces=[], strokes=[stroke], sides=["near"])
    )
    compute = analysis.compute
    monkeypatch.setattr(analysis, "compute", lambda *a: compute(*a) | dict(rallies=[rally]))
    builds = []
    real_build = report_mod.build

    def counted_build(*args, **kwargs):
        builds.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(report_mod, "build", counted_build)
    with TestClient(app) as client:
        ready(client)
        assert client.get("/api/matches/m1/report").status_code == 200
        assert client.get("/api/matches/m1/report").status_code == 200
        assert len(builds) == 1
        assert (
            client.put("/api/matches/m1/report/winner", json=dict(time=6, winner="me")).status_code
            == 200
        )
        assert len(builds) == 2
        assert client.get("/api/matches/m1/report").json()["rallies"][0]["winner"] == "me"
        assert len(builds) == 2


def test_read_cache_keeps_only_latest_revision_per_path_and_bounds_size(tmp_path):
    analysis._clear_read_cache()
    files = []
    for i in range(6):
        f = tmp_path / f"f{i}.json"
        f.write_text(json.dumps({"v": i}), encoding="utf-8")
        files.append(f)
        assert analysis._read(f, (i, 1)) == {"v": i}
    assert len(analysis._read_cache) == analysis._CACHE_LIMIT
    # Rewriting an existing path replaces its entry instead of keeping stale versions.
    files[-1].write_text(json.dumps({"v": 99}), encoding="utf-8")
    assert analysis._read(files[-1], (99, 2)) == {"v": 99}
    assert len(analysis._read_cache) == analysis._CACHE_LIMIT


def test_fast_3d_skips_gaps_and_enabling_them_queues_only_gaps(fake_bodies):
    app, asked = fake_bodies
    app.state.store.update_match("m1", lambda m: setattr(m, "scenes_gaps", False))
    with TestClient(app) as client:
        found = wait_for_scenes(client)
        assert found["ready"] == [0, 2, 3]
        assert found["pending"] == 0
        assert asked == [[0, 2, 3]]
        res = client.patch("/api/matches/m1", json={"scenes_gaps": True})
        assert res.status_code == 200 and res.json()["scenes_gaps"] is True
        for _ in range(100):
            after = client.get("/api/matches/m1/scenes").json()
            if after["state"] == "done" and 1000 in after["ready"]:
                break
            time.sleep(0.05)
        assert after["ready"] == [0, 2, 3, 1000]
        assert asked == [[0, 2, 3], [1000]]


def test_ball_trends_aggregates_received_balls_from_ready_matches(setup, monkeypatch):
    from tt_data.pipeline import report as report_mod

    app, _ = setup
    rally = dict(start=5, serve=6, end=8, hits=2)
    stroke = dict(time=6.2, rally=0, mine=True, kind="serve", sure=True)
    monkeypatch.setattr(
        analysis.strokes, "derive", lambda *_: dict(bounces=[], strokes=[stroke], sides=["near"])
    )
    compute = analysis.compute
    monkeypatch.setattr(analysis, "compute", lambda *a: compute(*a) | dict(rallies=[rally]))
    sample_shots = [
        dict(rally=0, time=6.5, mine=False, kind="forehand", land=[40.0, 100.0], speed=35,
             spin="top", ends="in", last=False),
        dict(rally=0, time=7.0, mine=True, kind="forehand", land=None, speed=None, spin=None,
             ends="net", last=True),
    ]
    real_build = report_mod.build
    monkeypatch.setattr(
        report_mod, "build", lambda *a, **kw: real_build(*a, **kw) | dict(shots=sample_shots)
    )
    with TestClient(app) as client:
        ready(client)
        client.put("/api/matches/m1/report/winner", json={"time": 6.0, "winner": "rival"})
        res = client.get("/api/trends/balls")
        assert res.status_code == 200
        matches = res.json()["matches"]
        assert len(matches) == 1 and matches[0]["id"] == "m1"
        assert matches[0]["balls"][0]["spin"] == "top"
        assert matches[0]["balls"][0]["how"] == "net"
        stats = matches[0]["stats"]
        assert stats["points_won"] == 0 and stats["points_total"] == 1
        assert stats["serve_won"] == 0 and stats["serve_total"] == 1
        assert stats["return_won"] == 0 and stats["return_total"] == 0
        assert stats["fh_miss"] == 1 and stats["fh_total"] == 1
        assert stats["avg_hits"] == 1.0
        assert stats["games"] == []


def test_ball_trends_includes_points_only_match_and_skips_empty_match(setup, monkeypatch):
    app, _ = setup
    rally = dict(start=5, serve=6, end=8, hits=2)
    stroke = dict(time=6.2, rally=0, mine=False, kind="serve", sure=True)
    monkeypatch.setattr(
        analysis.strokes, "derive", lambda *_: dict(bounces=[], strokes=[stroke], sides=["near"])
    )
    compute = analysis.compute
    monkeypatch.setattr(analysis, "compute", lambda *a: compute(*a) | dict(rallies=[rally]))
    with TestClient(app) as client:
        ready(client)
        # No shots/story and no known winner -> excluded from trends.
        assert client.get("/api/trends/balls").json() == {"matches": []}
        # Adding a winner includes the match with balls=[] and evolution stats.
        client.put("/api/matches/m1/report/winner", json={"time": 6.0, "winner": "me"})
        matches = client.get("/api/trends/balls").json()["matches"]
        assert len(matches) == 1 and matches[0]["balls"] == []
        stats = matches[0]["stats"]
        assert stats["points_won"] == 1 and stats["points_total"] == 1
        assert stats["return_won"] == 1 and stats["return_total"] == 1
        assert stats["games"] == []


def test_watcher_batches_uniform_poses_and_flushes_remainder(tmp_path, monkeypatch):
    import numpy as np

    batch_sizes = []
    monkeypatch.setattr(analysis.pose, "BATCH", 4)
    monkeypatch.setattr(analysis.pose, "choose", lambda: ("fake.pt", 960))

    def fake_batch(images, weights, right, network):
        batch_sizes.append(len(images))
        return [[] for _ in images]

    monkeypatch.setattr(analysis.pose, "estimate_batch", fake_batch)
    skeletons, warnings = [], []
    sample = analysis.watcher(tmp_path, True, 2.0, lambda _: None, skeletons, warnings)
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    for i in range(60):  # 2.0 s @ 30 fps -> ~22 pose samples (every 0.09s)
        sample(i / 30.0, img)
    sample.flush()
    assert not warnings
    assert max(batch_sizes) == 4
    assert sum(batch_sizes) == len(skeletons)
    assert len(skeletons) >= 20
    # Uniform spacing <= 0.12 s everywhere so cut.edits_of() (< 0.25 s) always works.
    times = [s["time"] for s in skeletons]
    assert all(b - a < 0.25 for a, b in zip(times, times[1:], strict=False))


def test_ball_only_scene_api_serves_from_plan_without_body_model(setup, monkeypatch):
    app, _ = setup

    def fake_teller(folder, config):
        code = (
            "import json, pathlib, sys; d = pathlib.Path(sys.argv[1]); "
            "d.joinpath('story.json').write_text(json.dumps({'signature': sys.argv[2]}))"
        )
        return [sys.executable, "-c", code, str(folder), config["story"]]

    def fake_planner(folder, config):
        scene_obj = dict(
            fps=30.0,
            start=1.0,
            end=3.0,
            me="near",
            quality="good",
            ball=[[76.0, 137.0, 20.0]],
            events=[],
            flights=["seen"],
            camera=dict(position=[76.0, 500.0, 140.0], forward=[0.0, -0.95, -0.3], fov=38.0),
        )
        index = dict(
            signature=config["signature"],
            rallies=[dict(rally=0, quality="good", time=1.2)],
            gaps=[],
            spins=dict(version=spin.VERSION, strokes=[]),
        )
        plan = dict(rallies=[dict(rally=0, scene=scene_obj)])
        code = (
            "import json, pathlib, sys; f = pathlib.Path(sys.argv[1]); f.mkdir(exist_ok=True); "
            "f.joinpath('plan.json').write_text(sys.argv[3]); "
            "f.joinpath('index.json').write_text(sys.argv[2])"
        )
        return [sys.executable, "-c", code, str(folder), json.dumps(index), json.dumps(plan)]

    monkeypatch.setattr(worker, "teller", fake_teller)
    monkeypatch.setattr(worker, "planner", fake_planner)

    with TestClient(app) as client:
        for _ in range(200):
            found = client.get("/api/matches/m1/scenes").json()
            if found.get("ball_ready") == [0] and found["state"] == "done":
                break
            time.sleep(0.05)
        assert found["ball_ready"] == [0]
        assert found["ready"] == []
        assert found["bodies_ready"] is False
        assert found["bodies_installed"] is False
        # GET /scenes/0 serves the ball-only scene straight from plan.json
        sc = client.get("/api/matches/m1/scenes/0")
        assert sc.status_code == 200
        assert sc.json()["players"] == {}
        assert sc.json()["ball"] == [[76.0, 137.0, 20.0]]
