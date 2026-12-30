import numpy as np
import pytest

from tt_data.pipeline import flight, shots


def lost(side, start, end, seconds, event="end"):
    """A last shot that goes from ``start`` to ``end``."""
    kinds = ["hit", "end"]
    path = flight.Flight(
        [flight.Node(k, 0.0, side) for k in kinds],
        np.array([start, end], dtype=float),
        np.array([1.0, 1.0 + seconds]),
        np.zeros((1, 3)),
        0.0,
        np.zeros(0),
        np.zeros(0),
    )
    return path, [dict(event="hit", at=start), dict(event=event, at=end)]


def test_a_long_ball_is_past_the_end_line():
    path, nodes = lost("near", (60, 300, 20), (90, -80, -30), 0.6)
    across, past = shots.missed(path, nodes, 0, "out", "near")
    assert 60 < across < 90
    assert shots.NET < past < shots.NET + 80  # it was at the height of the table before the end


def test_a_ball_lost_from_sight_is_followed_until_it_falls():
    path, nodes = lost("near", (60, 300, 20), (70, 20, 40), 0.4)
    _, past = shots.missed(path, nodes, 0, "out", "near")
    assert past > shots.NET


def test_both_ends_see_the_same_miss():
    path, nodes = lost("near", (30, 300, 20), (-60, 60, -10), 0.5)
    mine = shots.missed(path, nodes, 0, "out", "near")
    turned = [(152.5 - x, 274 - y, z) for x, y, z in (nodes[0]["at"], nodes[1]["at"])]
    path, nodes = lost("far", *turned, 0.5)
    assert mine[0] < 0  # by the left
    assert shots.missed(path, nodes, 0, "out", "far") == pytest.approx(mine, abs=0.2)


def test_an_out_ball_that_seems_to_touch_the_edge_is_put_past_it():
    path, nodes = lost("near", (60, 300, 20), (70, 5, -5), 0.6)
    across, past = shots.missed(path, nodes, 0, "out", "near")
    assert 60 < across < 80
    assert past == shots.NET + shots.BESIDE


def test_an_out_ball_that_falls_on_the_middle_of_the_table_is_not_placed():
    path, nodes = lost("near", (60, 300, 20), (75, 90, -5), 0.4)
    assert shots.missed(path, nodes, 0, "out", "near") is None


def test_a_ball_to_the_net_is_placed_across_it():
    path, nodes = lost("far", (60, -20, 20), (50, 137, 10), 0.3, "net")
    assert shots.missed(path, nodes, 0, "net", "far") == [102.5, 0.0]
