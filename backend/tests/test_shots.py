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


def test_faced_extracts_received_opponent_balls_with_spin_and_speed():
    def shot(rally, time, mine, land, speed, spin, ends, last):
        return dict(
            rally=rally, time=time, mine=mine, land=land, speed=speed, spin=spin, ends=ends,
            last=last,
        )

    sample = [
        shot(0, 1.0, False, [50.0, 90.0], 38, "top", "in", False),
        shot(0, 1.6, True, None, None, None, "net", True),
        shot(1, 5.0, False, [120.0, 60.0], 22, "back", "in", False),
        shot(1, 5.7, True, [80.0, 80.0], 30, "top", "in", False),
        shot(2, 9.0, False, [20.0, 110.0], 44, "top", "in", True),
    ]
    out = shots.faced(sample)
    assert [(b["rally"], b["spin"], b["speed"], b["how"]) for b in out] == [
        (0, "top", 38, "net"),
        (1, "back", 22, "back"),
        (2, "top", 44, "none"),
    ]


def test_load_or_compute_caches_spins_and_invalidates_on_outcome_change(tmp_path, monkeypatch):
    from tt_data.pipeline import spin

    calls = []

    def fake_of_story(told, data, results, width, height):
        calls.append([r[0] for r in results])
        kind = "top" if results[0][0] == "mine" else "back"
        return [dict(rally=0, time=1.5, mine=False, spin=kind)]

    monkeypatch.setattr(spin, "of_story", fake_of_story)
    told = dict(signature="sig-1", camera=dict(f=1), rallies=[[]])
    data = dict(sides=["near"])

    first = spin.load_or_compute(tmp_path, told, data, [("mine", "score")], 1920, 1080)
    second = spin.load_or_compute(tmp_path, told, data, [("mine", "score")], 1920, 1080)
    third = spin.load_or_compute(tmp_path, told, data, [("rival", "score")], 1920, 1080)

    assert first == second == [dict(rally=0, time=1.5, mine=False, spin="top")]
    assert third == [dict(rally=0, time=1.5, mine=False, spin="back")]
    assert calls == [["mine"], ["rival"]]
