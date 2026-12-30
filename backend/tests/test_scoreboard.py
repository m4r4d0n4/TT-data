import numpy as np

from tt_data.pipeline.scoreboard import finished, read_score, timeline


def test_deuce_and_reset():
    states = [(10, 10), (11, 10), (11, 11), (11, 12), (11, 13), (0, 0)]
    samples = [score for score in states for _ in range(4)]
    events = list(timeline(enumerate(samples)))
    assert [e["kind"] for e in events] == ["initial", *["point"] * 4, "reset"]
    assert not finished((11, 10))
    assert finished((11, 13))
    assert finished((11, 0))


def test_occlusion_and_missing_points():
    samples = [(4, 5)] * 4 + [None, (4, 0), (4, 0), (4, 0)] + [(4, 6)] * 4 + [(6, 6)] * 7
    events = list(timeline(enumerate(samples)))
    assert [(e["time"], e["kind"]) for e in events] == [
        (0, "initial"),
        (8, "point"),
        (12, "review"),
    ]
    assert read_score(np.zeros((80, 120, 3), dtype=np.uint8)) is None
