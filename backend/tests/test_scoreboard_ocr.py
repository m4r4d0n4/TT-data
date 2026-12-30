"""OCR of the flip-card scoreboard: card location, digit grouping and clip ranges."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tt_data.pipeline import scoreboard as sb

DATA = Path(__file__).resolve().parents[2] / "data"


def test_templates_cover_all_digits():
    assert set(sb.LABELS.tolist()) == set(range(10))
    assert sb.FEATURES.shape == (len(sb.LABELS), sb.N_FEATURES)
    assert np.isfinite(sb.FEATURES).all()
    # A stored template is its own nearest neighbour.
    dist = np.abs(sb.FEATURES - sb.FEATURES[0]).mean(axis=1)
    assert dist.argmin() == 0


def card_pair(texts=("11", "7")):
    """Two white cards with condensed dark digits on a dark board, already rectified."""
    cards = []
    for text in texts:
        card = np.full((100, 120, 3), 235, np.uint8)
        x = 12 if len(text) == 2 else 38
        cv2.putText(card, text, (x, 82), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (40, 40, 40), 7)
        cards.append(cv2.copyMakeBorder(cv2.resize(card, (40, 100)), 0, 0, 10, 10, 0, value=235))
    gap = np.full((100, 6, 3), 30, np.uint8)
    return np.hstack([gap, cards[0], gap, cards[1], gap])


def test_read_score_groups_digits_by_largest_gap(monkeypatch):
    img = card_pair(("11", "7"))
    assert len(sb.glyphs(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))) == 3
    digits = iter([1, 1, 7])
    monkeypatch.setattr(sb, "classify", lambda patch, aspect: (next(digits), 0.0))
    assert sb.read_score(img) == (11, 7)


def test_read_score_rejects_unknown_glyphs(monkeypatch):
    monkeypatch.setattr(sb, "classify", lambda patch, aspect: (3, 1.0))
    assert sb.read_score(card_pair(("3", "4"))) is None
    assert sb.read_score(np.zeros((80, 120, 3), np.uint8)) is None
    assert sb.read_score(np.full((80, 120, 3), 255, np.uint8)) is None


def synthetic_board(frame_size=(360, 640)):
    """Beige wall, dark board and two white cards with dark strokes. Returns frame, card box."""
    h, w = frame_size
    img = np.full((h, w, 3), (150, 195, 215), np.uint8)
    cv2.rectangle(img, (280, 150), (380, 215), (25, 25, 25), -1)
    x0, y0 = 300, 158
    for i in range(2):
        x = x0 + i * 32
        cv2.rectangle(img, (x, y0), (x + 28, y0 + 40), (245, 245, 245), -1)
        cv2.line(img, (x + 10, y0 + 6), (x + 10, y0 + 34), (40, 40, 40), 4)
        cv2.line(img, (x + 19, y0 + 6), (x + 19, y0 + 34), (40, 40, 40), 4)
    return img, (x0, y0, x0 + 60, y0 + 40)


@pytest.mark.parametrize("shift", [(0, 0), (0.3, -0.25), (-0.35, 0.3)])
def test_locate_cards_around_imprecise_roi(shift):
    frame, (x0, y0, x1, y1) = synthetic_board()
    fh, fw = frame.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    dx, dy = shift[0] * bw, shift[1] * bh
    corners = [
        ((x0 + dx) / fw, (y0 + dy) / fh),
        ((x1 + dx) / fw, (y0 + dy) / fh),
        ((x1 + dx) / fw, (y1 + dy) / fh),
        ((x0 + dx) / fw, (y1 + dy) / fh),
    ]
    reader = sb.FrameReader(corners)
    crop, offset, scale, centre = reader.region(frame)
    quad = sb.locate_cards(crop, centre)
    assert quad is not None
    quad = quad / scale + offset
    assert np.allclose(quad.mean(axis=0), [(x0 + x1) / 2, (y0 + y1) / 2], atol=6)
    assert abs(np.ptp(quad[:, 0]) - bw) < 8 and abs(np.ptp(quad[:, 1]) - bh) < 8


def test_degenerate_corners_raise():
    frame, _ = synthetic_board()
    with pytest.raises(ValueError):
        sb.FrameReader([(0.5, 0.5), (0.5001, 0.5), (0.5001, 0.5001), (0.5, 0.5001)])(frame)


SCORES = [((0, 0), 0.0), ((1, 0), 4.0), ((1, 1), 8.0), ((2, 1), 13.0)]  # (score, from sec)


@pytest.fixture(scope="module")
def coded_video(tmp_path_factory) -> Path:
    """10 fps video whose pixel values encode the score (read by a fake FrameReader)."""
    path = tmp_path_factory.mktemp("sb") / "coded.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    for i in range(170):
        score = next(s for s, at in reversed(SCORES) if i / 10 >= at)
        frame = np.zeros((64, 64, 3), np.uint8)
        frame[:, :32] = 40 + 40 * score[0]
        frame[:, 32:] = 40 + 40 * score[1]
        out.write(frame)
    out.release()
    return path


class FakeReader:
    def __init__(self, corners):
        pass

    def __call__(self, frame):
        return tuple(round((int(frame[32, x, 0]) - 40) / 40) for x in (16, 48))


def test_scan_whole_clip_and_ranges(coded_video, monkeypatch):
    monkeypatch.setattr(sb, "FrameReader", FakeReader)
    corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)]
    full = sb.scan(coded_video, corners)
    assert [(e["left"], e["right"], e["kind"]) for e in full] == [
        (0, 0, "initial"),
        (1, 0, "point"),
        (1, 1, "point"),
        (2, 1, "point"),
    ]
    assert [round(e["time"]) for e in full] == [0, 4, 8, 13]

    # Chunks of 5 s report absolute clip times and stay inside [start, end).
    chunk = sb.scan(coded_video, corners, start=5, end=10)
    assert [(e["left"], e["right"], e["kind"]) for e in chunk] == [
        (1, 0, "initial"),
        (1, 1, "point"),
    ]
    assert 5 <= chunk[0]["time"] < 6 and 7.9 <= chunk[1]["time"] < 8.5
    times = [t for t, _ in sb.sample_scores(coded_video, corners, 10, 15)]
    assert times and min(times) >= 10 and max(times) < 15
    assert sb.scan(coded_video, corners, start=12, end=10) == []
    assert sb.scan(coded_video, corners, start=100) == []


def real_match(match_id):
    state = DATA / "state.json"
    video = DATA / "matches" / match_id / "match.mp4"
    if not state.exists() or not video.exists():
        pytest.skip("datos reales no disponibles")
    calib = json.loads(state.read_text())["matches"][match_id]["calibration"]
    return video, [(p["x"], p["y"]) for p in calib["scoreboard_corners"]]


def test_real_clip_reads_points():
    video, corners = real_match("030c950798")
    events = sb.scan(video, corners)
    scores = [(e["left"], e["right"]) for e in events]
    assert (11, 12) in scores and (12, 12) in scores
    assert events[-1]["kind"] == "point" and 18 <= events[-1]["time"] <= 20


def test_real_long_match_chunk():
    video, corners = real_match("52b5cdb750")
    events = sb.scan(video, corners, start=56, end=64)
    assert [(e["left"], e["right"], e["kind"]) for e in events] == [
        (0, 0, "initial"),
        (1, 0, "point"),
    ]
    assert events[0]["time"] >= 56 and 59 <= events[1]["time"] < 62


def dark_board(left="3", right="10"):
    """Black board with white points and, in the middle, the games in small print."""
    image = np.full((sb.DARK_HEIGHT, 290, 3), 45, np.uint8)

    def draw(digit, x, width, height):
        card = np.zeros((90, 90), np.uint8)
        cv2.putText(card, digit, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, 255, 5)
        bx, by, bw, bh = cv2.boundingRect(card)
        width = width // 2 if digit == "1" else width
        ink = cv2.resize(card[by : by + bh, bx : bx + bw], (width, height))
        x -= width // 2
        image[55 : 55 + height, x : x + width][ink > 127] = 235

    for text, x in ((left, 75), (right, 197)):
        for i, digit in enumerate(text):
            draw(digit, x + 13 * (2 * i + 1 - len(text)), 20, 64)
    draw("0", 118, 18, 38)
    draw("1", 154, 18, 38)
    return image


def test_dark_board_leaves_the_games_out():
    numbers = sb.dark_numbers(dark_board())
    assert [len(side) for side in numbers] == [1, 2]
    assert sb.dark_numbers(np.full((sb.DARK_HEIGHT, 290, 3), 45, np.uint8)) is None


def test_dark_board_groups_digits_and_rejects_impossible_scores(monkeypatch):
    def read(*digits):
        found = iter(digits)
        monkeypatch.setattr(sb, "classify", lambda patch, aspect, known: (next(found), 0.0))
        return sb.read_dark(dark_board())

    assert read(3, 1, 0) == (3, 10)
    assert read(3, 4, 0) is None  # no two-digit score starts with 4
    assert read(3, 1, 5) is None  # 15-3 cannot happen


def test_real_dark_board_reads_a_whole_game():
    video, corners = real_match("05344607b1")
    events = sb.scan(video, corners, start=330, end=440)
    scores = [(e["left"], e["right"]) for e in events]
    # Every point of the game, read by eye from the video.
    assert scores == [
        *((0, n) for n in range(5)),
        (1, 4),
        *((2, n) for n in range(4, 11)),
        (3, 10),
        (3, 11),
    ]


def test_real_white_cards_are_not_taken_for_a_dark_board():
    video, corners = real_match("030c950798")
    cap = cv2.VideoCapture(str(video))
    assert sb.dark_reader(cap, corners) is None
    cap.release()


def test_a_dark_board_of_another_shape_is_read(tmp_path, monkeypatch):
    """Bigger digits and a foot wider than the top, as in the boards of some clubs."""
    monkeypatch.setattr(sb, "classify", lambda patch, aspect, known: (3, 0.0))
    board = dark_board("3", "3")
    h, w = board.shape[:2]
    top = np.float32([[100, 100], [340, 100], [340, 340], [40, 340]])
    way = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), top)
    frame = cv2.warpPerspective(board, way, (640, 480), borderValue=(45, 45, 45))
    path = tmp_path / "board.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    for _ in range(40):
        video.write(frame)
    video.release()
    corners = (top.mean(0) + (top - top.mean(0)) / 1.9) / [640, 480]
    assert sb.DarkReader(corners)(frame) is None
    cap = cv2.VideoCapture(str(path))
    reader = sb.dark_reader(cap, corners)
    cap.release()
    assert reader is not None and reader(frame) == (3, 3)


def test_real_board_wider_at_the_foot():
    video, corners = real_match("97111750bf")
    cap = cv2.VideoCapture(str(video))
    reader = sb.dark_reader(cap, corners)
    cap.release()
    assert reader is not None and reader.shapes
