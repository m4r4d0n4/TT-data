from tt_data.pipeline import ball, playback


def test_flight_rejects_stationary_and_erratic_blobs():
    a, b, c = [(10, 10, 4)], [(30, 20, 4)], [(50, 31, 4)]
    assert ball.flight(a, b, c, 1) == [(10, 10), (30, 20), (50, 31)]
    assert ball.flight(a, a, a, 1) is None
    assert ball.flight(a, b, a, 1) is None


def test_torso_filter_preserves_crossings_gaps_and_stale_observations():
    joints = [None] * 17
    joints[5], joints[6] = [0.3, 0.2], [0.7, 0.2]
    joints[11], joints[12] = [0.3, 0.8], [0.7, 0.8]
    frame = dict(time=1, people=[joints])
    shirt = dict(time=1, track=[[0.4, 0.4], [0.5, 0.5], [0.6, 0.6]])
    crossing = dict(time=1, track=[[0.1, 0.4], [0.5, 0.5], [0.9, 0.6]])
    keep = [crossing, dict(shirt, estimated=True), dict(shirt, time=2)]
    assert playback.filter_events([shirt, *keep], [frame]) == keep
    joints[5] = None
    assert playback.filter_events([shirt], [frame]) == [shirt]
