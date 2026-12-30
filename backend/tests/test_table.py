"""Finding the table: what fits a real one, whatever else the network says."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.models import MatchSegment
from tt_data.pipeline import space, table

W, H = 1920, 1080
CORNERS = [(0.29, 0.45), (0.46, 0.42), (0.65, 0.5), (0.41, 0.56)]


@pytest.fixture(scope="module")
def scene():
    """A drawn table and where each of its points is seen."""
    camera = space.locate(CORNERS, None, W, H)
    image = np.full((H, W, 3), 60, np.uint8)
    for _, line in space.LINES:
        a, b = camera.project(line).round().astype(int).tolist()
        cv2.line(image, a, b, (255, 255, 255), 3, cv2.LINE_AA)
    return camera, image, camera.project(table.POINTS)


def heat(places):
    """What the network would say: point -> (x, y, confidence) in the image."""
    result = np.zeros((len(table.POINTS), H // 4, W // 4), np.float32)
    for i, (x, y, sure) in places.items():
        result[i, int(y / 4), int(x / 4)] = sure
    return result


def test_wrong_points_do_not_move_the_table(scene):
    camera, image, seen = scene
    places = {i: (*p, 0.9) for i, p in enumerate(seen)}
    places |= {1: (300, 900, 0.9), 5: (1700, 200, 0.8), 12: (100, 100, 1.0)}
    found = table.find(image, lambda _: heat(places))
    real = camera.project(table.POINTS[[4, 5, 1, 0]])  # far end first
    assert np.linalg.norm(np.array(found["corners"]) * [W, H] - real, axis=1).max() < 4
    json.dumps(found)


def test_without_a_clear_table_nothing_is_proposed(scene):
    _, image, seen = scene
    chance = np.random.default_rng(1).uniform([0, 0], [W, H], (13, 2))
    assert table.find(image, lambda _: heat({i: (*p, 0.9) for i, p in enumerate(chance)})) is None
    few = {i: (*seen[i], 0.9) for i in (0, 1, 4)}
    assert table.find(image, lambda _: heat(few)) is None


def test_the_table_is_looked_for_once(tmp_path, monkeypatch):
    app = create_app(Settings.from_data_dir(tmp_path))
    store = app.state.store
    match = MatchSegment(id="m1", source_id="s", name="x", start_sec=0, end_sec=9, duration_sec=9)
    store.upsert_match(match.model_copy(update=dict(status="ready")))
    store.match_dir("m1").mkdir(parents=True, exist_ok=True)
    store.match_video_path("m1").touch()
    monkeypatch.setattr(space, "background", lambda _: None)
    with TestClient(app) as client:
        assert client.get("/api/matches/m1/table").json() == {"found": None}  # not installed
        times = []
        answer = dict(corners=CORNERS, posts=[])
        monkeypatch.setattr(table, "looker", lambda _: None)
        monkeypatch.setattr(table, "find", lambda *_: times.append(1) or answer)
        for _ in range(2):
            found = client.get("/api/matches/m1/table").json()["found"]
            assert np.allclose(found["corners"], CORNERS)
    assert len(times) == 1


def test_people_in_the_way_need_two_moments_that_agree(monkeypatch):
    def seen(shift, error):
        return dict(corners=[(x + shift, y) for x, y in CORNERS], posts=[], error=error)

    monkeypatch.setattr(space, "background", lambda _: "empty")
    monkeypatch.setattr(space, "moments", lambda *_: ["a", "b", "c", "d"])
    answers = {"a": seen(0.1, 1), "c": seen(0, 3), "d": seen(0.001, 2)}
    monkeypatch.setattr(table, "find", lambda image, _: answers.get(image))
    assert table.search("video", None) == answers["d"]
    del answers["d"]
    assert table.search("video", None) is None


def test_guess_initial_side_picks_far_or_near_from_references(tmp_path, monkeypatch):
    from tt_data.models import BBox, PlayerReference, SourceVideo
    from tt_data.pipeline import pose, strokes

    # Synthetic frame: green shirt at far end, blue shirt at near end.
    frame = np.full((180, 320, 3), 120, dtype=np.uint8)
    frame[40:105, 85:135] = (30, 200, 30)  # BGR green around (0.34, 0.42)
    frame[65:135, 160:215] = (200, 40, 20)  # BGR blue around (0.58, 0.56)

    def joints_at(x, y):
        j = [None] * 17
        j[5], j[6] = (x - 0.04, y - 0.04), (x + 0.04, y - 0.04)
        j[11], j[12] = (x - 0.03, y + 0.06), (x + 0.03, y + 0.06)
        j[13], j[14] = (x - 0.03, y + 0.10), (x + 0.03, y + 0.10)
        return dict(joints=j)

    monkeypatch.setattr(strokes, "read_frame", lambda *_: (frame, 0.0))
    monkeypatch.setattr(
        pose, "estimate", lambda *_: [joints_at(0.34, 0.42), joints_at(0.58, 0.56)]
    )

    # Reference points to green player -> far; reference to blue player -> near.
    ref_green = [(tmp_path / "proxy.mp4", 1.0, (0.27, 0.23, 0.42, 0.58))]
    ref_blue = [(tmp_path / "proxy.mp4", 1.0, (0.50, 0.36, 0.67, 0.75))]
    assert strokes.guess_initial_side(tmp_path / "m.mp4", CORNERS, ref_green, tmp_path, 60) == "far"
    assert strokes.guess_initial_side(tmp_path / "m.mp4", CORNERS, ref_blue, tmp_path, 60) == "near"
    assert strokes.guess_initial_side(tmp_path / "m.mp4", CORNERS, [], tmp_path, 60) is None

    # End-to-end /api/matches/{id}/table includes player_side when source has references.
    app = create_app(Settings.from_data_dir(tmp_path / "app"))
    store = app.state.store
    src = SourceVideo(
        id="s1",
        url="https://example.com",
        title="t",
        duration_sec=120,
        status="ready",
        player_references=[
            PlayerReference(reference_time_sec=1.0, bbox=BBox(x1=0.27, y1=0.23, x2=0.42, y2=0.58))
        ],
    )
    store.upsert_source(src)
    store.source_proxy_path("s1").parent.mkdir(parents=True, exist_ok=True)
    store.source_proxy_path("s1").touch()
    match = MatchSegment(
        id="m1", source_id="s1", name="x", start_sec=0, end_sec=60, duration_sec=60
    )
    store.upsert_match(match.model_copy(update=dict(status="ready")))
    store.match_dir("m1").mkdir(parents=True, exist_ok=True)
    store.match_video_path("m1").touch()
    monkeypatch.setattr(table, "looker", lambda _: None)
    monkeypatch.setattr(table, "search", lambda *_: dict(corners=CORNERS, posts=[]))
    with TestClient(app) as client:
        body = client.get("/api/matches/m1/table").json()
        assert body["player_side"] == "far"
        assert np.allclose(body["found"]["corners"], CORNERS)
        # Excluded references must omit player_side.
        store.upsert_source(
            src.model_copy(
                update=dict(
                    player_references=[
                        PlayerReference(
                            excluded=True,
                            reference_time_sec=1.0,
                            bbox=BBox(x1=0.27, y1=0.23, x2=0.42, y2=0.58),
                        )
                    ]
                )
            )
        )
        assert "player_side" not in client.get("/api/matches/m1/table").json()
        # Unexpected errors inside guess_initial_side must never break GET /table.
        store.upsert_source(src)
        monkeypatch.setattr(
            strokes, "guess_initial_side", lambda *a, **kw: (_ for _ in ()).throw(ZeroDivisionError)
        )
        fallback = client.get("/api/matches/m1/table").json()
        assert "player_side" not in fallback and np.allclose(fallback["found"]["corners"], CORNERS)
