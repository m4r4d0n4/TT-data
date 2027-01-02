"""The correction of the rackets with what the video shows, without its networks."""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
import rackets  # noqa: E402

RACKET = dict(at=[0.0, 16.0, 0.0], grip=[0.0, 0.0, 0.0], normal=[0.0, 0.0, 1.0])
# In the plan, the height is the third coordinate. This camera looks straight at the racket.
UPRIGHT = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
LENS = rackets.Lens(
    dict(rotation=UPRIGHT, translation=[0, 0, 400], centre=[960, 540], focal=1500.0, bend=0.0)
)
COUNT = 24


def arm():
    """A still arm: the elbow, the hand 25 cm away and the racket upwards."""
    still = np.repeat(np.eye(3)[None], COUNT, axis=0)
    elbow = np.zeros((COUNT, 3))
    return elbow + [25.0, 0, 0], still, elbow, still, still


def seen(way):
    """Tip, neck and end of the handle in the image."""
    marks = np.array([[0, 16 + rackets.BLADE, 0], [0, 16 - rackets.BLADE, 0], [0, 0, 0.0]])
    return LENS.project(arm()[0][:, None] + marks @ way.transpose(0, 2, 1))[0]


def across(way):
    """Angle of the racket in the image, in degrees."""
    points = seen(way)
    return np.degrees(np.arctan2(*(points[:, 0] - points[:, 2]).T))


def test_turns_and_matrices_are_the_same():
    turns = np.random.default_rng(0).normal(size=(50, 4))
    turns /= np.linalg.norm(turns, axis=1, keepdims=True)
    again = rackets.matrices_to_turns(rackets.turns_to_matrices(turns))
    assert np.abs((turns * again).sum(axis=1)) == pytest.approx(1)
    assert ((again[1:] * again[:-1]).sum(axis=1) >= 0).all()  # no sudden changes of sign


def test_the_racket_turns_to_where_it_is_seen():
    angle = np.radians(35)
    turned = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    real = np.repeat(turned[None], COUNT, axis=0)
    frames = [i for i in range(COUNT) if i % 5]  # it is not found in all of them
    hand, _ = rackets.match(LENS, arm(), RACKET, frames, seen(real)[frames], np.ones(len(frames)))
    assert np.abs(across(arm()[1]) - across(real)).min() > 30
    assert np.abs(across(hand) - across(real)).max() < 6
    assert np.degrees(np.arccos(hand[:, 2, 2])).max() < 10  # the blade keeps its tilt


def test_a_racket_already_in_place_does_not_move():
    still = arm()[1]
    hand, fore = rackets.match(LENS, arm(), RACKET, range(COUNT), seen(still), np.ones(COUNT))
    assert np.abs(hand - still).max() < 0.01 and np.abs(fore - still).max() < 0.01


def test_what_jumps_away_is_another_thing():
    spot, size = LENS.project(arm()[0] + [0, 16.0, 0])
    points = seen(arm()[1])
    found = [(i, 0.7, points[i] + (30 * size[i] if 10 <= i < 14 else 0)) for i in range(COUNT)]
    kept = [i for i, *_ in rackets.steady(found, spot, size)]
    assert kept == [i for i in range(COUNT) if not 10 <= i < 14]
    assert rackets.steady([], spot, size) == []


def test_of_several_rackets_the_one_of_the_player_is_taken():
    points = np.array([[0, 0], [0, 40], [0, 60.0]])
    found = [(0.9, points + 400, None), (0.6, points, None), (0.3, points, None)]
    best = rackets.pick(found, np.zeros(2), np.array([0, 20.0]), 3.0)
    assert best[1] == 0.6
    assert rackets.pick(found[:1], np.zeros(2), np.array([0, 20.0]), 3.0) is None


def test_rackets_auto_selects_device_and_respects_explicit_override(monkeypatch, tmp_path):
    import racket_net

    loaded = []

    def fake_load(kind, file, dev):
        loaded.append((kind.__name__, file.name, dev))
        return object()

    monkeypatch.setattr(racket_net, "load", fake_load)

    for expected in ("cuda", "mps", "cpu"):
        loaded.clear()
        monkeypatch.setattr(racket_net, "torch_device", lambda dev=expected: dev)
        net = racket_net.Rackets(tmp_path)
        assert net.device == expected
        assert loaded == [("Detector", "detector.pt", expected), ("Pose", "points.pt", expected)]

    loaded.clear()
    monkeypatch.setattr(racket_net, "torch_device", lambda: "mps")
    net = racket_net.Rackets(tmp_path, device="cpu")
    assert net.device == "cpu"
    assert loaded == [("Detector", "detector.pt", "cpu"), ("Pose", "points.pt", "cpu")]


def test_rackets_look_caps_batch_on_mps(monkeypatch):
    class FakeVideo:
        def __init__(self, total):
            self.total = total
            self.pos = 0

        def set(self, _prop, value):
            self.pos = int(value)

        def grab(self):
            self.pos += 1
            return self.pos <= self.total

        def read(self):
            self.pos += 1
            if self.pos > self.total:
                return False, None
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

    batches = []

    def fake_net(crops):
        batches.append(len(crops))
        return [[] for _ in crops]

    frames = list(range(20))
    spot = np.full((20, 2), [320.0, 240.0])
    size = np.full(20, 1.0)
    players = {"near": (spot, size)}

    monkeypatch.setattr(rackets, "batch_size", lambda default, *, mps: min(default, mps))
    rackets.look(fake_net, FakeVideo(20), frames, players, LENS)
    assert max(batches) <= 8

    batches.clear()
    monkeypatch.setattr(rackets, "batch_size", lambda default, *, mps: default)
    rackets.look(fake_net, FakeVideo(20), frames, players, LENS)
    assert batches[0] == rackets.BATCH
