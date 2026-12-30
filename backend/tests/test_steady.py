"""A knock of the camera has to disappear; a still camera must not be touched."""

import cv2
import numpy as np
import pytest

from tt_data.pipeline import steady
from tt_data.pipeline.frames import read_frame

W, H, FPS = 640, 360, 10


def film(path, shift):
    """A textured wall with somebody walking by; ``shift(t)`` moves the camera."""
    noise = np.random.default_rng(3).integers(0, 255, (60, 100, 3), np.uint8)
    wall = cv2.resize(noise, (1000, 600), interpolation=cv2.INTER_CUBIC)
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(80 * FPS):
        x, y = shift(i / FPS)
        frame = wall[100 + y : 100 + y + H, 100 + x : 100 + x + W].copy()
        cv2.rectangle(frame, (i % W, 100), (i % W + 80, H), (0, 0, 200), -1)
        video.write(frame)
    video.release()
    return path


def test_a_knock_disappears(tmp_path):
    path = film(tmp_path / "match.mp4", lambda t: (0, 0) if t < 52.3 else (25, -14))
    before = read_frame(path, 5)[0]
    moved = steady.straighten(path)
    assert moved == [pytest.approx(52.3, abs=0.4)]
    after = read_frame(path, 70)[0]
    place = (slice(20, 95), slice(30, 600))  # without the edge nor the passer-by
    assert np.abs(before[place].astype(int) - after[place]).mean() < 12
    assert steady.straighten(path) == []


def test_a_still_camera_is_left_alone(tmp_path):
    path = film(tmp_path / "match.mp4", lambda t: (30, 0) if 40 < t < 46 else (0, 0))
    before = path.read_bytes()
    assert steady.straighten(path) == []
    assert path.read_bytes() == before
