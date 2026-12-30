"""Shared fixtures: a small synthetic match video (no network, no GPU)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

W, H, FPS = 320, 180, 10
DURATION = 40  # seconds
PLAYER_ON = (10.0, 30.0)  # player visible in [10, 30)
TABLE_PX = [(100, 70), (220, 70), (250, 120), (70, 120)]  # far_l, far_r, near_r, near_l


def draw_player(img: np.ndarray, x: int, y: int) -> tuple[int, int, int, int]:
    """Black shirt, green band, black shorts, skin head/legs. Returns its box."""
    w, h = 30, 80
    cv2.rectangle(img, (x + 8, y), (x + 22, y + 12), (140, 170, 220), -1)  # head
    cv2.rectangle(img, (x, y + 12), (x + w, y + 36), (15, 15, 15), -1)  # shirt
    cv2.rectangle(img, (x, y + 36), (x + w, y + 46), (40, 220, 120), -1)  # green band
    cv2.rectangle(img, (x + 2, y + 46), (x + w - 2, y + 60), (20, 20, 20), -1)  # shorts
    cv2.rectangle(img, (x + 6, y + 60), (x + w - 6, y + h), (140, 170, 220), -1)  # legs
    return x, y, x + w, y + h


def draw_umpire(img: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = 270, 60, 30, 60
    cv2.rectangle(img, (x + 8, y), (x + 22, y + 12), (140, 170, 220), -1)
    cv2.rectangle(img, (x, y + 12), (x + w, y + h), (15, 15, 15), -1)
    return x, y, x + w, y + h


def background() -> np.ndarray:
    img = np.full((H, W, 3), (170, 150, 40), np.uint8)  # teal floor
    img[:60] = (150, 200, 220)  # beige wall
    cv2.fillPoly(img, [np.array(TABLE_PX, np.int32)], (140, 60, 40))
    return img


def make_frame(t: float) -> np.ndarray:
    img = background()
    draw_umpire(img)
    if PLAYER_ON[0] <= t < PLAYER_ON[1]:
        draw_player(img, 130 + int(10 * np.sin(t)), 90)
    return img


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("video") / "match.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(DURATION * FPS):
        writer.write(make_frame(i / FPS))
    writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path
