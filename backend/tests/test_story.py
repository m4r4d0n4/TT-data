import numpy as np
import pytest

from tt_data.pipeline import chain, flight, gesture, sound, story, strokes
from tt_data.pipeline.player_finder import Signature

from .test_scenes import camera

STAND = {"near": (50.0, 330.0, 40.0), "far": (100.0, -55.0, 60.0)}


class Still(story.People):
    """Two players who do not move."""

    def __init__(self):
        pass

    def at(self, time, side):
        return STAND[side]

    def wrist(self, time, side):
        return None


@pytest.fixture(scope="module")
def rally():
    """Serve, return and a third stroke that is not returned, with some noise."""
    cam = camera()
    kinds = [
        ("hit", "near", 1.0, (60, 290, 20)),
        ("bounce", "near", 1.14, (65, 225, 2)),
        ("bounce", "far", 1.5, (90, 60, 2)),
        ("hit", "far", 1.72, (100, -20, 25)),
        ("bounce", "near", 2.1, (50, 215, 2)),
        ("hit", "near", 2.32, (40, 300, 28)),
        ("bounce", "far", 2.66, (110, 50, 2)),
        ("end", "far", 2.9, (140, -60, 28)),
    ]
    points = np.array([k[3] for k in kinds], dtype=float)
    times = np.array([k[2] for k in kinds])
    when = np.arange(1.0, 2.9, 1 / 30)
    path = flight.along(points, times, np.zeros((len(kinds) - 1, 3)), when)
    noise = np.random.default_rng(1).normal(0, 1, (len(when), 2))
    hits = [(k[2], k[1]) for k in kinds if k[0] == "hit"]
    bounces = [(k[2], k[1]) for k in kinds if k[0] == "bounce"]
    return cam, np.c_[when, cam.project(path) + noise], hits, bounces, path


def tell(cam, sights, hits, bounces):
    span = dict(start=1.0, end=2.9)
    return story.tell(cam, sights, span, hits, bounces, Still())


def kinds_of(told):
    return [n.kind for n in told["path"].nodes]


def test_the_whole_rally_is_told_in_centimetres(rally):
    cam, sights, hits, bounces, path = rally
    told = tell(cam, sights, hits, bounces)
    assert told["far"]["cost"] < told["near"]["cost"]
    best = told["far"]
    assert kinds_of(best)[:7] == ["hit", "bounce", "bounce", "hit", "bounce", "hit", "bounce"]
    made = best["path"]
    inside = (sights[:, 0] > made.times[0]) & (sights[:, 0] < made.times[6])
    gap = np.linalg.norm(made.at(sights[inside, 0]) - path[inside], axis=1)
    assert np.median(gap) < 12
    assert "wrong" not in made.checks()


def test_what_nobody_saw_is_worked_out(rally):
    cam, sights, hits, bounces, _ = rally
    hidden = np.abs(sights[:, 0] - 2.1) < 0.09
    told = tell(cam, sights[~hidden], hits, [b for b in bounces if b[0] != 2.1])
    made = story.pick(told)[0]["path"]
    lost = [i for i, n in enumerate(made.nodes) if 1.8 < n.time < 2.3]
    assert [made.nodes[i].kind for i in lost] == ["bounce"]
    assert made.nodes[lost[0]].guessed
    assert np.linalg.norm(made.points[lost[0]] - [50, 215, 2]) < 25


def test_a_shoe_is_not_the_ball(rally):
    cam, sights, hits, bounces, _ = rally
    strange = sights.copy()
    strange[[12, 25, 40], 1:] += [[150, 90], [-200, 40], [90, -160]]
    worth = chain.trust(strange[:, 0], strange[:, 1:])
    assert worth[[12, 25, 40]].max() < 0.7
    assert np.median(worth) == 1
    told = tell(cam, strange, hits, bounces)
    assert told["far"]["cost"] < told["near"]["cost"]


def test_too_few_sights_tell_nothing(rally):
    cam, sights, hits, bounces, _ = rally
    assert tell(cam, sights[:5], hits, bounces) == {}


def test_a_stored_story_is_the_same(rally):
    cam, sights, hits, bounces, _ = rally
    told = story.pick(tell(cam, sights, hits, bounces))[0]
    kept = story.unpack(story.pack(told, 1.0))
    assert kept.checks() == told["path"].checks()
    when = sights[5:30, 0]
    assert np.allclose(kept.at(when), told["path"].at(when), atol=1)


def test_the_known_winner_chooses_the_story():
    near, far = dict(cost=50.0), dict(cost=58.0)
    both = dict(near=near, far=far)
    assert story.pick(both) == (near, None)  # too close to call
    assert story.pick(both, "near") == (far, "far")
    assert story.pick(both, "far") == (near, "near")
    assert story.pick(dict(near=near, far=dict(cost=99.0))) == (near, "near")
    # Against all evidence, it is not believed.
    assert story.pick(dict(near=near, far=dict(cost=500.0)), "near") == (near, None)
    assert story.pick({}) == (None, None)


def clicks(times, loud, seconds=30):
    rng = np.random.default_rng(0)
    wave = rng.normal(0, 0.01, seconds * sound.RATE).astype(np.float32)
    ring = np.exp(-np.arange(400) / 80) * np.sin(np.arange(400) * 2 * np.pi * 9000 / sound.RATE)
    for t in times:
        at = int(t * sound.RATE)
        wave[at : at + 400] += loud * ring
    return wave


def test_bounces_are_heard_even_if_the_sound_is_late():
    bounces = np.arange(1, 29, 0.9)
    ear = sound.Ear(*sound.onsets(clicks(bounces + 0.12, 1.0)), bounces)
    assert ear.useful
    assert all(np.abs(ear.peaks - t).min() < 0.02 for t in bounces)
    assert ear.loud(bounces).min() > 1 > 0 > np.median(ear.loud(bounces + 0.4))


def test_a_noisy_hall_is_of_no_use():
    assert not sound.Ear(*sound.onsets(clicks([], 0)), np.arange(1, 29, 0.9)).useful


def arm(wrist, middle=0.5):
    joints = [None] * 17
    joints[5], joints[6] = [middle - 0.03, 0.3], [middle + 0.03, 0.3]
    joints[11], joints[12] = [middle - 0.02, 0.5], [middle + 0.02, 0.5]
    joints[8], joints[10] = [(middle + wrist) / 2, 0.38], [wrist, 0.4]
    return joints


def test_a_stroke_looks_the_same_from_both_ends_and_with_both_hands():
    joints = arm(0.6)
    turned = [j and [1 - j[0], j[1]] for j in joints]
    other = list(turned)
    for a, b in ((5, 6), (7, 8), (9, 10), (11, 12)):
        other[a], other[b] = turned[b], turned[a]
    poses = lambda j: gesture.track([dict(time=1.0, people=[j])], [1.0], j, 1.0)  # noqa: E731
    here = gesture.features(poses(joints), (0.62, 0.4), "near", "right")
    assert np.allclose(gesture.features(poses(turned), (0.38, 0.4), "far", "right"), here)
    assert np.allclose(gesture.features(poses(other), (0.38, 0.4), "near", "left"), here)


def test_change_of_ends_is_noticed_without_marks(monkeypatch):
    rng = np.random.default_rng(0)
    clothes = dict(red=np.eye(6)[0], blue=np.eye(6)[3])

    class Capture:
        def __init__(self, *_):
            self.time = 0

        def set(self, _, value):
            self.time = value / 1000

        def read(self):
            return True, self.time

        def release(self):
            pass

    def look(time, side):
        first = (side == "near") == (time < 100)
        noisy = clothes["red" if first else "blue"] + rng.uniform(0, 0.2, 6)
        return Signature((noisy / noisy.sum())[None])

    monkeypatch.setattr(strokes.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(strokes, "look", look)
    rallies = [dict(serve=10.0 * i, end=10.0 * i + 4) for i in range(20)]
    rallies = [r if i < 10 else dict(serve=r["serve"] + 60, end=r["end"] + 60)
               for i, r in enumerate(rallies)]  # fmt: skip
    found = [
        dict(rally=i, side=side, time=r["serve"] + k / 2, joints=side)
        for i, r in enumerate(rallies)
        for k, side in enumerate(["near", "far", "near", "far"])
    ]
    assert strokes.swapped("v", found, rallies, "far") == ["far"] * 10 + ["near"] * 10
    monkeypatch.setattr(strokes, "look", lambda time, side: look(0, side))
    assert strokes.swapped("v", found, rallies, "near") == ["near"] * 20


def test_the_serve_leaves_from_the_racket(rally):
    cam, sights, _, _, _ = rally
    wrist = np.array([60.0, 296.0, 8.0])
    # The first moments are of the throw: the ball is still in the other hand.
    kept = sights[(sights[:, 0] > 1.07) & (sights[:, 0] < 1.5)]
    thrown = np.array([(t, *cam.project(np.array([[105.0, 300, 25]]))[0]) for t in (0.97, 1.0)])
    kept = np.r_[thrown, kept]
    rest = [flight.Node("bounce", 1.14, "near"), flight.Node("bounce", 1.5, "far")]

    def gap(**known):
        path = flight.solve(cam, kept, [flight.Node("hit", 0.97, "near", **known), *rest])
        return np.linalg.norm(path.points[0] - [60, 290, 20])

    assert gap(wrist=tuple(wrist)) < 0.6 * gap()


def test_nobody_hits_the_ball_under_the_floor(rally):
    cam, sights, _, _, _ = rally
    nodes = [flight.Node("hit", 1.0, "near"), flight.Node("bounce", 1.14, "near")]
    low = sights[sights[:, 0] < 1.14].copy()
    low[:, 2] += np.linspace(500, 0, len(low))
    assert flight.solve(cam, low, nodes).points[0, 2] > flight.LOWEST - 15


def rival_strokes(near_left, count=20, kind="forehand"):
    """Strokes of somebody whose wrists are at 0.4 and 0.6, with the ball next to one."""
    joints = [None] * 17
    for i, spot in {5: (0.45, 0.4), 6: (0.55, 0.4), 11: (0.46, 0.6), 12: (0.54, 0.6)}.items():
        joints[i] = spot
    joints[9], joints[10] = (0.4, 0.5), (0.6, 0.5)
    times = np.arange(count) * 2.0
    data = dict(
        poses=[dict(time=t, people=[joints]) for t in times],
        strokes=[dict(time=t, mine=False, kind=kind) for t in times],
    )
    ball = 0.39 if near_left else 0.61
    return data, np.array([(t, ball, 0.5) for t in times])


def test_the_hand_of_the_rival_is_the_one_close_to_the_ball():
    assert story.hand_of_rival(*rival_strokes(True)) == "left"
    assert story.hand_of_rival(*rival_strokes(False)) == "right"
    # Few strokes, or only serves, tell nothing.
    assert story.hand_of_rival(*rival_strokes(True, count=5)) == "right"
    assert story.hand_of_rival(*rival_strokes(True, kind="serve")) == "right"
    assert story.hand_of_rival(dict(poses=[], strokes=[]), np.empty((0, 3))) == "right"


def test_default_workers_respects_env_and_bounds(monkeypatch):
    monkeypatch.setenv("TT_STORY_WORKERS", "3")
    assert story._default_workers() == 3
    monkeypatch.setenv("TT_STORY_WORKERS", "0")
    assert story._default_workers() == 1
    monkeypatch.setenv("TT_STORY_WORKERS", "invalid")
    assert 1 <= story._default_workers() <= 4
    monkeypatch.delenv("TT_STORY_WORKERS", raising=False)
    assert 1 <= story._default_workers() <= 4


def test_prepare_parallel_matches_sequential_bit_for_bit(tmp_path, monkeypatch):
    import json

    import cv2

    from tt_data.pipeline import space

    # Real camera projection for 2 synthetic rallies so spawned workers run real story.tell().
    w, h = 640, 360
    corners = [(0.3, 0.4), (0.7, 0.4), (0.8, 0.7), (0.2, 0.7)]
    posts = [(0.25, 0.55), (0.75, 0.55)]
    cam = space.locate(corners, posts, w, h)

    video = tmp_path / "match.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for _ in range(5):
        writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()

    # Build 2 simple rallies with poses, bounces, audio peaks and trail points projected by cam.
    rallies = [
        dict(start=1.0, serve=1.1, end=1.8, hits=2),
        dict(start=5.0, serve=5.1, end=5.8, hits=2),
    ]
    bounces = []
    trail = []
    strokes_list = []
    poses = []
    near_joints = [None] * 17
    sample_pose = {
        5: [0.46, 0.65],
        6: [0.54, 0.65],
        11: [0.47, 0.80],
        12: [0.53, 0.80],
        10: [0.56, 0.70],
    }
    for idx, pt in sample_pose.items():
        near_joints[idx] = pt
    for r_idx, r in enumerate(rallies):
        t0 = r["start"]
        bounces.append(dict(time=t0 + 0.15, x=76.0, y=220.0, zone=dict(half="near")))
        bounces.append(dict(time=t0 + 0.45, x=76.0, y=60.0, zone=dict(half="far")))
        strokes_list.append(dict(rally=r_idx, time=t0 + 0.05, side="near", mine=True, kind="serve"))
        strokes_list.append(
            dict(rally=r_idx, time=t0 + 0.65, side="far", mine=False, kind="forehand")
        )
        for k in range(8):
            poses.append(dict(time=round(t0 + k * 0.1, 3), people=[near_joints]))
        for k in range(15):
            t = t0 + 0.05 + k * 0.04
            y = 260.0 - k * 15.0
            z = 20.0 + 18.0 * np.sin(np.pi * (k % 7) / 7)
            px, py = cam.project(np.array([[76.0, y, z]]))[0]
            pt = [float(px / w), float(py / h)]
            trail.append(dict(time=round(t, 3), track=[pt, pt, pt]))

    # Real sound.Ear instance with clear peaks at the bounces so worker pickling of ear is tested.
    audio_t = np.arange(0.0, 7.0, 0.002)
    strength = np.zeros_like(audio_t)
    for bt in (1.15, 1.45, 5.15, 5.45):
        strength[np.abs(audio_t - bt) < 0.006] = 6.0
    real_ear = sound.Ear(audio_t, strength, [1.15, 1.45, 5.15, 5.45])
    assert real_ear.useful
    monkeypatch.setattr(story, "camera_of", lambda *a, **kw: cam)
    monkeypatch.setattr(story.sound, "listen", lambda *a, **kw: real_ear)

    outputs = []
    for workers in (1, 2):
        folder = tmp_path / f"w{workers}"
        folder.mkdir()
        (folder / "analysis.json").write_text(
            json.dumps(dict(bounces=bounces, trail=trail, poses=poses, rallies=rallies)),
            encoding="utf-8",
        )
        (folder / "strokes.json").write_text(
            json.dumps(dict(sides=["near", "near"], strokes=strokes_list)),
            encoding="utf-8",
        )
        prog = []
        job = dict(
            match=str(folder),
            video=str(video),
            story=f"sig-{workers}",
            corners=corners,
            posts=posts,
            hand="right",
        )
        story.prepare(job, progress=prog.append, workers=workers)
        assert prog and prog[-1] == 1.0 and len(prog) == 2
        saved = json.loads((folder / "story.json").read_text(encoding="utf-8"))
        saved.pop("signature")
        outputs.append(saved)

    assert outputs[0] == outputs[1]


def test_worker_run_kills_process_group_on_stop(tmp_path):
    import os
    import sys
    import time

    from tt_data import worker

    pid_file = tmp_path / "child.pid"
    script = (
        "import pathlib, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid))\n"
        "time.sleep(60)\n"
    )
    started = time.monotonic()

    def check():
        if pid_file.exists() or time.monotonic() - started > 5:
            raise worker.Stopped("cancel")

    with pytest.raises(worker.Stopped):
        worker.run([sys.executable, "-c", script], check, lambda: False, lambda *_: None, every=0.1)

    assert pid_file.exists()
    child_pid = int(pid_file.read_text().strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            alive = False
            break
    assert not alive
