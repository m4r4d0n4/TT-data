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
