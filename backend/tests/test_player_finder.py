from __future__ import annotations

import numpy as np

from tests.conftest import background, draw_player, draw_umpire, make_frame
from tt_data.pipeline import player_finder as pf


def _frame_with_player() -> tuple[np.ndarray, tuple, tuple]:
    img = background()
    ump = draw_umpire(img)
    box = draw_player(img, 130, 90)
    return img, box, ump


def test_colour_names_basic_categories() -> None:
    hsv = np.array([[[0, 0, 10], [0, 0, 250], [0, 0, 120], [60, 255, 200]]], np.uint8)
    names = pf.colour_names(hsv)[0].tolist()
    assert names[:3] == [0, 1, 2]
    assert names[3] >= 4


def test_signature_prefers_player_over_umpire() -> None:
    img, box, ump = _frame_with_player()
    ref = pf.signature_from_box(img, box)
    other_img = make_frame(15.0)
    ump_sig = pf.signature_from_box(other_img, ump)
    assert ref is not None and ump_sig is not None
    assert pf.similarity(ref, ref) > 0.99
    assert pf.similarity(ref, ump_sig) < 0.9
    round_trip = pf.Signature.from_list(ref.to_list())
    assert pf.similarity(ref, round_trip) > 0.99


class _BoxDetector(pf.PersonDetector):
    """Fake detector returning fixed boxes (player + umpire when present)."""

    def __init__(self) -> None:
        super().__init__(weights=None)  # type: ignore[arg-type]

    @property
    def available(self) -> bool:
        return True

    def detect_scored(self, frame_bgr):  # noqa: ANN001, ANN201
        boxes = [((270, 60, 300, 120), 0.9)]
        # Player present if the green band colour is in the frame.
        if (np.abs(frame_bgr.astype(int) - (40, 220, 120)).sum(axis=2) < 40).any():
            cols = np.flatnonzero(
                (np.abs(frame_bgr.astype(int) - (40, 220, 120)).sum(axis=2) < 40).any(axis=0)
            )
            x = int(cols.min())
            boxes.append(((x, 90, x + 30, 170), 0.9))
        return boxes


def test_negatives_suppress_umpire_only_frames() -> None:
    img, box, _ = _frame_with_player()
    det = _BoxDetector()
    model = pf.build_model([(img, box)], det)
    assert len(model.negatives) == 1  # the umpire
    with_player, _ = pf.score_frame(make_frame(20.0), model, det)
    without, _ = pf.score_frame(make_frame(35.0), model, det)
    assert with_player > 0.8
    assert without < 0.3


def test_sliding_window_fallback_finds_player() -> None:
    img, box, _ = _frame_with_player()
    model = pf.build_model([(img, box)], None)
    assert model.negatives == []
    score, found = pf.score_frame(make_frame(20.0), model, None)
    assert score > 0.85
    assert found is not None
    cx = (found[0] + found[2]) / 2
    assert 120 < cx < 175
    empty, _ = pf.score_frame(make_frame(35.0), model, None)
    assert empty < score


def test_build_intervals_hysteresis_merge_and_min_length() -> None:
    times = np.arange(0, 200, 5.0)
    scores = np.zeros_like(times)
    scores[(times >= 20) & (times < 60)] = 0.8
    scores[(times >= 60) & (times < 70)] = 0.45  # dip above low threshold (0.45) -> kept
    scores[(times >= 70) & (times < 90)] = 0.8
    scores[(times >= 120) & (times < 125)] = 0.9  # single spike -> too short
    scores[(times >= 150) & (times < 180)] = 0.7
    intervals = pf.build_intervals(
        times,
        scores,
        threshold=0.5,
        merge_gap_sec=10,
        min_segment_sec=15,
        sample_interval_sec=5,
        duration_sec=200,
    )
    spans = [(i.start_sec, i.end_sec) for i in intervals]
    assert spans == [(17.5, 87.5), (147.5, 177.5)]
    assert intervals[0].max_score == 0.8
    assert 20 <= intervals[0].best_time_sec < 90


def test_build_intervals_merges_gaps() -> None:
    times = np.arange(0, 100, 5.0)
    scores = np.where((times < 30) | (times >= 60), 0.9, 0.0)
    merged = pf.build_intervals(times, scores, 0.5, 35, 5, 5, 100, smooth_window=1)
    split = pf.build_intervals(times, scores, 0.5, 20, 5, 5, 100, smooth_window=1)
    assert len(merged) == 1 and len(split) == 2


def test_build_intervals_empty() -> None:
    assert pf.build_intervals([], [], 0.5, 10, 10, 5) == []


def test_negative_only_penalises_candidates_near_where_it_was_seen() -> None:
    img, box, ump = _frame_with_player()
    player = pf.signature_from_box(img, box)
    umpire = pf.signature_from_box(img, ump)
    assert player is not None and umpire is not None
    model = pf.PlayerModel(
        positives=[pf.Reference(player, (30, 80))],
        # A "negative" that looks exactly like the player, seen at the right edge.
        negatives=[pf.Negative(player, (0.9, 0.5))],
    )
    at_negative = model.score(player, (0.9, 0.5))
    far_away = model.score(player, (0.3, 0.5))
    assert at_negative < 0.6
    assert far_away > 0.95
    # Without position information every negative counts fully.
    assert model.score(player) == at_negative


def test_person_detector_forwards_torch_device(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from tt_data import device

    calls: list[dict] = []

    class FakeBoxes:
        xyxy = np.array([[10.0, 20.0, 40.0, 80.0]])
        conf = np.array([0.85])

    class FakeModel:
        def predict(self, _frame, **kw):
            calls.append(kw)
            return [SimpleNamespace(boxes=FakeBoxes())]

    det = pf.PersonDetector(tmp_path / "yolo11n.pt")
    monkeypatch.setattr(det, "_load", lambda: FakeModel())
    monkeypatch.setattr(device, "torch_device", lambda: "mps")

    res = det.detect_scored(np.zeros((64, 64, 3), dtype=np.uint8))
    assert res == [((10, 20, 40, 80), 0.85)]
    assert calls == [{"classes": [0], "conf": 0.25, "verbose": False, "device": "mps"}]
