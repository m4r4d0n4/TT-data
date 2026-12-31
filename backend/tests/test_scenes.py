import json
import sys
import time

import cv2
import numpy as np
import pytest

from tt_data import worker
from tt_data.pipeline import flight, scenes, space, spin

WIDTH, HEIGHT = 1920, 1080


def camera():
    """Behind the near player, two metres to the left and one above the table."""
    position, target = np.array([-170.0, 740.0, 100.0]), np.array([76.0, 137.0, 0.0])
    ahead = (target - position) / np.linalg.norm(target - position)
    # The world is left-handed: seen from the near end, x grows to the right.
    right = np.cross([0, 0, 1.0], ahead)
    right /= np.linalg.norm(right)
    right = right if right[0] > 0 else -right
    down = np.cross(ahead, right)
    down = down if down[2] < 0 else -down
    rotation = np.array([right, down, ahead])
    centre = np.array([WIDTH / 2, HEIGHT / 2])
    return space.Camera(rotation, -rotation @ position, 1800.0, centre, 0.0, 0.0)


def table(cam):
    corners = np.c_[space.TABLE_CORNERS_CM, np.zeros(4)]
    posts = np.array([[0, 137, 0], [152.5, 137, 0.0]])
    size = [WIDTH, HEIGHT]
    return (cam.project(corners) / size).tolist(), (cam.project(posts) / size).tolist()


def test_camera_is_recovered_from_the_marks():
    cam = camera()
    found = space.locate(*table(cam), WIDTH, HEIGHT)
    assert found.error < 0.1
    assert np.allclose(found.position, cam.position, atol=3)
    spot = np.array([40.0, 60.0, 0.0])
    assert np.allclose(found.meet(cam.project(spot)[0], 2, 0.0), spot, atol=0.5)


def test_marks_that_are_not_a_table_are_refused():
    with pytest.raises(ValueError):
        space.locate([(0.1, 0.1), (0.9, 0.12), (0.2, 0.15), (0.15, 0.9)], [], WIDTH, HEIGHT)


def test_curved_lens_goes_and_comes_back():
    cam = camera()
    bent = space.Camera(cam.rotation, cam.translation, cam.focal, cam.centre, 0.06, 0.0)
    points = np.array([[0, 0, 0], [152.5, 274, 30.0]])
    assert np.allclose(bent.straighten(bent.project(points)), cam.project(points), atol=0.01)


def test_the_racket_of_a_return_faces_the_other_player():
    points = np.array([[90, 60, 2], [100, -20, 25], [50, 215, 2.0]])
    nodes = [flight.Node("bounce", 1.5, "far"), flight.Node("hit", 1.72, "far"),
             flight.Node("bounce", 2.1, "near")]  # fmt: skip
    times = np.array([1.5, 1.72, 2.1])
    made = flight.Flight(nodes, points, times, np.zeros((2, 3)), 0.0, np.zeros(0), np.zeros(0))
    assert made.faces()[1][1] > 0.8


def person(cam, x, y):
    """Joints of somebody standing there, in the format of the detector."""
    heights = {0: 90, 5: 65, 6: 65, 11: 15, 12: 15, 15: -68, 16: -68}
    joints = [None] * 17
    for i, z in heights.items():
        aside = 0 if i == 0 else 15 if i % 2 else -15
        joints[i] = (cam.project([x + aside, y, z])[0] / [WIDTH, HEIGHT]).tolist()
    return joints


def test_follows_the_player_and_not_who_watches():
    cam, size = camera(), np.array([WIDTH, HEIGHT])
    frames = []
    for i in range(20):
        player, umpire = person(cam, 60 + 3 * i, 330), person(cam, 330, 137)
        frames.append(dict(time=i / 10, people=[umpire, player] if i % 2 else [player, umpire]))
    seen = scenes.follow(frames, cam, size, "near")
    assert len(seen) == 20
    for i, (_, joints) in enumerate(seen):
        assert joints == frames[i]["people"][i % 2]


def test_whoever_crouches_behind_the_table_is_not_far_away():
    # From the stands, with the legs hidden and the trunk leaning towards the camera.
    position, target = np.array([76.0, 1640.0, 600.0]), np.array([76.0, 137.0, 0.0])
    ahead = (target - position) / np.linalg.norm(target - position)
    right = np.array([1.0, 0, 0])
    rotation = np.array([right, [0, ahead[2], -ahead[1]], ahead])
    rotation[1] *= -np.sign(rotation[1][2])
    centre = np.array([WIDTH / 2, HEIGHT / 2])
    cam = space.Camera(rotation, -rotation @ position, 3500.0, centre, 0.0, 0.0)
    joints = [None] * 17
    body = {5: (60, -40, 30), 6: (95, -40, 30), 11: (65, -62, 12), 12: (90, -62, 12)}
    for joint, spot in body.items():
        joints[joint] = (cam.project(np.array(spot, float))[0] / [WIDTH, HEIGHT]).tolist()
    spot = scenes.whereabouts(joints, cam, np.array([WIDTH, HEIGHT]))
    assert abs(spot[1] + 40) < 60 and scenes.LOW <= spot[2] <= scenes.HIGH


def test_ball_only_exists_during_its_flight():
    nodes = [dict(at=[0, 0, 0], time=1.0), dict(at=[0, 100, 0], time=1.5)]
    track = scenes.ball_track(dict(nodes=nodes, pushes=[[0, 0, 0]]), [0.9, 1.0, 1.25, 1.6])
    assert track[0] is None and track[3] is None
    assert track[2][2] > 10  # half way it is in the air


def test_pending_rallies(tmp_path):
    rallies = [dict(rally=i, quality=q) for i, q in enumerate(["good", "none", "good", "good"])]
    index = dict(signature="a", rallies=rallies, gaps=[dict(rally=1000), dict(rally=1001)])
    (tmp_path / "index.json").write_text(json.dumps(index))
    assert scenes.read(tmp_path, "b") is None
    assert scenes.pending(tmp_path, scenes.read(tmp_path, "a")) == [0, 2, 3, 1000, 1001]
    assert scenes.pending(tmp_path, scenes.read(tmp_path, "a"), include_gaps=False) == [0, 2, 3]
    (tmp_path / "0.json").touch()
    (tmp_path / "1000.skip").touch()
    assert scenes.pending(tmp_path, index) == [2, 3, 1001]
    # The warm-up goes last.
    assert scenes.pending(tmp_path, index, [2]) == [3, 1001, 2]
    assert scenes.finished(tmp_path) == {0}


def test_gaps_and_rallies_cover_the_whole_match():
    shown = [dict(start=10.0, end=15.0), dict(start=70.0, end=75.0)]
    pieces = scenes.gaps(shown, ["near", "far"], [11, 71], 80.0)
    spans = sorted([(a, b) for a, b, _ in pieces] + [(r["start"], r["end"]) for r in shown])
    assert spans[0][0] == 0 and spans[-1][1] == 80
    assert all(a[1] == pytest.approx(b[0]) for a, b in zip(spans, spans[1:], strict=False))
    assert all(b - a <= scenes.PIECE + 0.01 for a, b, _ in pieces)
    # The change of ends is half way between the two serves.
    assert {me for a, _, me in pieces if a < 41} == {"near"}
    assert {me for a, _, me in pieces if a >= 41} == {"far"}


def python(code):
    return [sys.executable, "-c", code]


def nothing():
    return False


def test_worker_tells_its_progress():
    told = []
    code = "print('ruido'); print(0.5)"
    worker.run(python(code), lambda: None, nothing, lambda p, _: told.append(p))
    assert told == [0.5]


def test_worker_that_fails_says_why():
    with pytest.raises(RuntimeError, match="sin memoria"):
        worker.run(python("raise SystemExit('sin memoria')"), lambda: None, nothing, print)


def test_worker_is_stopped_or_postponed():
    slow = python("import time; time.sleep(60)")

    def stop():
        raise worker.Stopped

    start = time.monotonic()
    with pytest.raises(worker.Stopped):
        worker.run(slow, stop, nothing, print, every=0.1)
    with pytest.raises(worker.Postponed):
        worker.run(slow, lambda: None, lambda: True, print, every=0.1)
    assert time.monotonic() - start < 10


def test_white_lines_correct_the_marks():
    cam = camera()
    image = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
    for _, line in space.LINES:
        a, b = cam.project(line)
        ends = [tuple(int(v * 16) for v in p) for p in (a, b)]
        cv2.line(image, *ends, (240, 240, 240), 4, cv2.LINE_AA, 4)
    corners, posts = table(cam)
    moved = np.array(corners) + np.array([[4, 3], [-4, 2], [3, -4], [-3, -3]]) / [WIDTH, HEIGHT]
    first = space.locate(moved.tolist(), posts, WIDTH, HEIGHT)
    better = space.refine(first, image, moved.tolist())
    tips = np.c_[space.TABLE_CORNERS_CM, np.zeros(4)]

    def miss(c):
        return np.linalg.norm(c.project(tips) - cam.project(tips), axis=1).mean()

    assert miss(better) < miss(first) / 2


def spun_rally(cam, turn, noise):
    """A stroke with that spin, and what the camera sees of it."""
    start, speed = np.array([60.0, 290.0, 25.0]), np.array([90.0, -560.0, 160.0])
    # The flight ends where it reaches the table.
    fine = np.arange(0.01, 0.9, 0.001)
    way = spin.fly(start, speed, turn, fine)
    land = int(np.argmax(way[:, 2] < 2))
    times = np.arange(0.02, fine[land], 1 / 30)
    path = spin.fly(start, speed, turn, times)
    sights = np.c_[times + 5, cam.project(path) + noise.normal(0, 1, (len(times), 2))]
    ends = [("hit", "far", 4.5, [80, -20, 25]), ("hit", "near", 5.0, start.tolist())]
    ends += [("bounce", "far", 5 + float(fine[land]), way[land].tolist())]
    nodes = [dict(zip(("kind", "side", "time", "at"), n, strict=True)) for n in ends]
    pushes = [[0, 0, 0], [0, 0, 0]]
    return dict(nodes=nodes, checks=["seen", "seen"], pushes=pushes), sights


@pytest.mark.parametrize(("turn", "name"), [(0.4, "top"), (-0.4, "back")])
def test_spin_is_told_from_the_flight(turn, name):
    cam, noise = camera(), np.random.default_rng(3)
    made, ball = spun_rally(cam, turn, noise)
    assert spin.strokes_of(made, ball, cam) == [(5.0, "near", name)]
    # Nothing is said of a flight that is hardly seen, nor of the serve.
    assert spin.strokes_of(made, ball[:3], cam) == [(5.0, "near", None)]
    serve = dict(made, nodes=made["nodes"][1:], checks=["seen"], pushes=[[0, 0, 0]])
    assert spin.strokes_of(serve, ball, cam) == []


def test_unclear_spin_is_not_told():
    assert spin.name(0.05, 0.1) is None
    assert spin.name(0.6, 0.9) is None
    assert spin.name(-0.3, 0.1) == "back"


def test_ball_only_scene_loads_from_plan_without_bodies(tmp_path):
    from tt_data.pipeline import scene3d

    sample_scene = dict(
        fps=30.0,
        start=1.0,
        end=4.0,
        me="near",
        quality="good",
        ball=[[76.0, 137.0, 20.0], [76.0, 100.0, 12.0]],
        events=[dict(kind="hit", side="near", time=2.0, at=[76.0, 220.0, 20.0])],
        flights=["seen"],
        camera=dict(position=[76.0, 500.0, 140.0], forward=[0.0, -0.95, -0.3], fov=38.0),
    )
    (tmp_path / "plan.json").write_text(
        json.dumps(dict(rallies=[dict(rally=2, scene=sample_scene)])), encoding="utf-8"
    )
    index = dict(rallies=[dict(rally=0, quality="none"), dict(rally=2, quality="good")])
    assert scenes.ball_ready(index) == [2]
    loaded = scenes.ball_scene(tmp_path, 2)
    assert loaded is not None and loaded["players"] == {}
    assert scenes.ball_scene(tmp_path, 99) is None

    # scene3d.load_scene falls back to plan.json even when 2.json and bodies.json do not exist.
    sc = scene3d.load_scene(tmp_path, 2)
    assert sc is not None and sc["ball"] == sample_scene["ball"]
    plan = scene3d.pick_bullet_time_plan(
        tmp_path, [2], {2: (0.0, 5.0)}, {}, style="ball", camera_mode="follow"
    )
    assert plan is not None
    assert plan.bodies is None
    assert plan.style == "ball"
    assert plan.camera_mode == "follow"
