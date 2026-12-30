import pytest

from tt_data.pipeline.occlusion import bridge


def samples(ys):
    return [(i / 30, [] if y is None else [(100 + 20 * i, y, 6)]) for i, y in enumerate(ys)]


@pytest.mark.parametrize("gap", [2, 3, 4, 5])
def test_hidden_bounce(gap):
    data = samples([60, 70, 80] + [None] * (gap - 1) + [80, 70, 60])
    _, line, (t, x, y) = bridge(data, 2, 2 + gap, 1)
    assert t == gap / 2
    assert x == 140 + 10 * gap
    assert y == 86 + 5 * gap
    assert line[1] == (x, y - 6)


def test_no_bounce_during_flight():
    _, _, hit = bridge(samples([10, 20, None, 40, 50]), 1, 3, 1)
    assert hit is None


def test_reject_visible_long_or_unconfirmed():
    assert bridge(samples([10, 20, 30, 20, 10]), 1, 3, 1) is None
    assert bridge(samples([10, 20, None, 20]), 1, 3, 1) is None
    assert bridge(samples([10, 20] + [None] * 5 + [20, 10]), 1, 7, 1) is None
    data = samples([10, 20, None, 20, 10])
    data[-1] = (4 / 30, [(140, 10, 6)])
    assert bridge(data, 1, 3, 1) is None
