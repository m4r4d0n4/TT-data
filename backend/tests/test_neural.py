from pathlib import Path

import cv2
import numpy as np
import pytest

from tt_data.pipeline import neural, playback

CORNERS = [(0.29, 0.45), (0.48, 0.42), (0.65, 0.50), (0.41, 0.56)]


def flight(vx, before, after, gravity=1.0, turn=1):
    """Six frames down, contact at frame 5.5, six frames up."""
    points = []
    for i in range(12):
        t = i - 5.5
        vy = before if t < 0 else -after
        x = 700 + vx * t * (turn if t > 0 else 1)
        points.append((x, 500 + vy * t + gravity * t * t / 2))
    return points


def test_bounce_between_frames():
    points = flight(20, 12, 9)
    (_, at, x, y, _), *rest = neural.bounces(points, list(range(12)), 1)
    assert not rest
    assert at == pytest.approx(5.5, abs=0.3)
    assert (x, y) == (pytest.approx(700, abs=8), pytest.approx(500, abs=6))


def test_racket_and_free_flight_are_not_bounces():
    run = list(range(12))
    assert not neural.bounces(flight(20, 12, 9, turn=-1), run, 1)
    arc = [(400 + 20 * i, 300 + (i - 6) ** 2) for i in run]
    assert not neural.bounces(arc, run, 1)


def test_runs_split_jumps_and_drop_isolated_points():
    line = [(100 + 20 * i, 100) for i in range(6)]
    points = [*line, None, None, None, (900, 100), None, *[(x + 500, 300) for x, _ in line]]
    assert list(neural.runs(points, 1)) == [list(range(6)), list(range(11, 17))]
    assert list(neural.runs([line[0], None, *line[2:]], 1)) == [[0, 2, 3, 4, 5]]


def test_crop_contains_table_and_keeps_aspect():
    for w, h in ((1920, 1080), (1280, 720)):
        x, y, cw, ch = neural.crop_box(CORNERS, w, h)
        assert x >= 0 and y >= 0 and x + cw <= w and y + ch <= h
        assert cw / ch == pytest.approx(neural.SIZE[0] / neural.SIZE[1], rel=0.01)
        assert all(x < a * w < x + cw and y < b * h < y + ch for a, b in CORNERS)


def test_peak_is_subpixel():
    ys, xs = np.mgrid[:40, :60]
    heat = np.exp(-((xs - 30.4) ** 2 + (ys - 12) ** 2) / 4)
    x, y, confidence = neural.peak(heat)
    assert (x, y) == (pytest.approx(30.4, abs=0.15), pytest.approx(12, abs=0.05))
    assert confidence > 0.9
    assert neural.peak(np.zeros((4, 4)))[2] == 0


def test_scan_maps_detections_to_the_video(tmp_path, monkeypatch):
    """The whole path from frames to table coordinates, with a stand-in network."""
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
    truth = [(x + 170, y + 20) for x, y in flight(20, 12, 9)]
    rng = np.random.default_rng(0)
    for x, y in truth:
        frame = np.full((1080, 1920, 3), int(rng.integers(20, 90)), np.uint8)
        cv2.circle(frame, (int(x), int(y)), 7, (255, 255, 255), -1)
        writer.write(frame)
    writer.release()

    def detect(triples, weights):
        return [neural.peak(cv2.GaussianBlur(t[1][:, :, 0], (9, 9), 0) - 100.0) for t in triples]

    monkeypatch.setattr(neural, "detect", detect)
    weights = tmp_path / "w.pt2"
    weights.touch()
    trail = []
    events = neural.scan(path, CORNERS, 0, 1, weights, None, trail)
    assert len(events) == 1
    assert events[0]["time"] == pytest.approx(5.5 / 30, abs=0.02)
    assert events[0]["track"][1][0] * 1920 == pytest.approx(870, abs=12)
    assert events[0]["track"][1][1] * 1080 == pytest.approx(520, abs=10)
    assert len(trail) >= 8


def test_falls_back_without_weights(monkeypatch):
    monkeypatch.setattr(playback.ball, "scan", lambda *args: ["classic"])
    missing = Path("no-existe.pt2")
    assert playback.track_ball(None, (), 0, 1, missing) == (["classic"], False)


def test_video_frames_handles_early_break_and_bad_video(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    for i in range(40):
        writer.write(np.full((48, 64, 3), i, np.uint8))
    writer.release()

    # Early exit with tiny prefetch queue must stop & join cleanly without deadlocking.
    seen = []
    with neural._video_frames(path, 0, 5, prefetch=2) as (w, h, frames):
        assert (w, h) == (64, 48)
        for t, _ in frames:
            seen.append(t)
            if len(seen) == 3:
                break
    assert len(seen) == 3

    # Unreadable video raises ValueError cleanly and joins reader thread.
    with (
        pytest.raises(ValueError, match="abrir"),
        neural._video_frames(tmp_path / "missing.mp4", 0, 5),
    ):
        pass


def test_detect_device_and_precision_selection(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from tt_data import device

    weights = tmp_path / "utt-wasb.pt2"
    weights.touch()
    triple = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]

    # CPU -> Unavailable (falls back to classic ball tracker)
    monkeypatch.setattr(device, "torch_device", lambda: "cpu")
    with pytest.raises(neural.Unavailable):
        neural.detect([triple], weights)

    # Track calls for MPS (FP32 contiguous) vs CUDA (FP16 channels_last)
    records = []

    class FakeTensor:
        def __init__(self, dev="cpu", is_half=False, mem=None):
            self.dev = dev
            self.is_half = is_half
            self.mem = mem

        def to(self, arg=None, *, memory_format=None):
            return FakeTensor(
                dev=arg if isinstance(arg, str) else self.dev,
                is_half=self.is_half,
                mem=memory_format or self.mem,
            )

        def permute(self, *_a):
            return self

        def float(self):
            return FakeTensor(self.dev, False, self.mem)

        def half(self):
            return FakeTensor(self.dev, True, self.mem)

        def new_tensor(self, _val):
            return self

        def view(self, *_a):
            return self

        def __truediv__(self, _other):
            return self

        def __sub__(self, _other):
            return self

    class FakeHeat:
        def __getitem__(self, _idx):
            return SimpleNamespace(
                float=lambda: SimpleNamespace(
                    cpu=lambda: SimpleNamespace(
                        numpy=lambda: np.zeros((1, 4, 4), dtype=np.float32)
                    )
                )
            )

    def fake_load(_w, dev):
        def call(x):
            records.append((dev, x.dev, x.is_half, x.mem))
            return FakeHeat()

        return call

    from contextlib import nullcontext

    fake_torch = SimpleNamespace(
        channels_last="channels_last",
        inference_mode=nullcontext,
        from_numpy=lambda _arr: FakeTensor(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(neural, "_load", fake_load)

    monkeypatch.setattr(device, "torch_device", lambda: "mps")
    assert len(neural.detect([triple], weights)) == 1
    assert records[-1] == ("mps", "mps", False, None)

    monkeypatch.setattr(device, "torch_device", lambda: "cuda")
    assert len(neural.detect([triple], weights)) == 1
    assert records[-1] == ("cuda", "cuda", True, "channels_last")
