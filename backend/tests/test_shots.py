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


def test_load_or_compute_caches_per_rally_and_survives_bad_cache(tmp_path, monkeypatch):
    from tt_data.pipeline import spin

    calls = []

    def fake_rally(index, stories, winner, side, ball, camera, scale, weights_path=None):
        calls.append((index, winner, side))
        kind = "top" if winner == "mine" else "back"
        return [dict(rally=index, time=1.5 + index, mine=side == "near", spin=kind)]

    monkeypatch.setattr(spin, "_story_rally", fake_rally)
    monkeypatch.setattr(spin.story, "camera_from", lambda cam: cam)
    told = dict(signature="sig-1", camera=dict(f=1), rallies=[[], []])
    data = dict(sides=["near", "near"], trail=[])

    first = spin.load_or_compute(
        tmp_path, told, data, [("mine", "score"), ("rival", "score")], 1920, 1080
    )
    second = spin.load_or_compute(
        tmp_path, told, data, [("mine", "score"), ("rival", "score")], 1920, 1080
    )
    assert first == second
    assert calls == [(0, "mine", "near"), (1, "rival", "near")]

    # Changing only rally 1 recomputes only rally 1.
    third = spin.load_or_compute(
        tmp_path, told, data, [("mine", "score"), ("mine", "score")], 1920, 1080
    )
    assert [s["spin"] for s in third] == ["top", "top"]
    assert calls[-1:] == [(1, "mine", "near")] and len(calls) == 3

    # Changing both side and winner (same end_of) still invalidates because side is in the key.
    fourth = spin.load_or_compute(
        tmp_path,
        told,
        dict(sides=["far", "near"], trail=[]),
        [("rival", "score"), ("mine", "score")],
        1920,
        1080,
    )
    assert fourth[0]["mine"] is False and calls[-1:] == [(0, "rival", "far")]

    # Corrupted spins.json falls back cleanly to recomputing.
    (tmp_path / "spins.json").write_text("[]", encoding="utf-8")
    calls.clear()
    spin.load_or_compute(tmp_path, told, data, [("mine", "score"), ("rival", "score")], 1920, 1080)
    assert len(calls) == 2


def test_of_rally_attaches_spin_within_window_including_serves():
    def node(event, kind, side, t, at):
        return dict(event=event, kind=kind, side=side, time=t, at=at, guessed=False, stand=None)

    nodes = [
        node("serve", "hit", "near", 1.0, [70.0, 260.0, 15.0]),
        node("own", "bounce", "near", 1.15, [70.0, 210.0, 0.0]),
        node("bounce", "bounce", "far", 1.45, [80.0, 60.0, 0.0]),
        node("hit", "hit", "far", 1.70, [80.0, -10.0, 15.0]),
        node("bounce", "bounce", "near", 2.10, [60.0, 200.0, 0.0]),
    ]
    tale = dict(
        nodes=nodes, pushes=[[0, 0, 0]] * 4, checks=["seen"] * 4, cost=1.0, errors=[], seen=[]
    )
    spins = [
        dict(rally=0, time=1.02, mine=True, spin="back"),
        dict(rally=0, time=1.73, mine=False, spin="top"),
    ]
    found, _ = shots.of_rally(0, {"near": tale}, [], "near", "rival", spins=spins)
    assert len(found) == 2
    assert found[0]["kind"] == "serve" and found[0]["spin"] == "back"
    assert found[1]["mine"] is False and found[1]["spin"] == "top"


def test_spin_v2_recovers_topspin_and_backspin_without_weights():
    from tt_data.pipeline import spin_v2

    params = spin_v2.PhysicsParams()
    cam_pos = np.array([260.0, -520.0, 130.0])
    dt = np.array([-0.36, -0.30, -0.24, -0.18, -0.12, -0.06, 0.05, 0.11, 0.17, 0.23])
    is_post = dt > 0
    vel_in = np.array([10.0, 480.0, -240.0])
    strokes_in = []
    for w_top_rps in (40.0, -35.0):
        pos = np.broadcast_to(np.array([0.0, 0.0, spin_v2.BALL_RADIUS_CM]), (len(dt), 3)).copy()
        w_in = spin_v2._spin_to_rh(np.array([w_top_rps * spin_v2.RAD_PER_RPS, 0.0, 0.0]), vel_in)
        vo, wo = spin_v2._bounce_rh(vel_in, w_in, params)
        vel = np.where(is_post[:, None], vo, vel_in)
        omega = np.where(is_post[:, None], wo, w_in)
        h = dt / 12
        for _ in range(12):
            pos, vel, omega = spin_v2._rk4_step(pos, vel, omega, h, params)
        d = pos - cam_pos
        rays = d / np.linalg.norm(d, axis=-1, keepdims=True)
        strokes_in.append(
            spin_v2.CanonicalStroke(cam_pos, rays, dt, is_post, sigma_rad=1.5 / 1400.0)
        )
    assert spin_v2.estimate_many(strokes_in, weights_path=None) == ["top", "back"]
