import numpy as np

from tt_data.pipeline.player_finder import build_intervals


def test_uniform_background_separates_two_appearances():
    for period in (2, 5, 10):
        times = np.arange(0, 3600, period)
        scores = np.full(times.shape, 0.87)
        scores[(times >= 300) & (times < 600)] = 0.97
        scores[(times >= 2100) & (times < 2600)] = 0.96
        scores[1500 // period] = 0.99
        spans = build_intervals(times, scores, 0.5, 60, 60, period, 3600)
        assert len(spans) == 2
        assert 200 < spans[0].start_sec <= 300 < 590 <= spans[0].end_sec < 700
        assert 2000 < spans[1].start_sec <= 2100 < 2590 <= spans[1].end_sec < 2700


def test_continuous_high_match_is_not_arbitrarily_split():
    times = np.arange(0, 3600, 5)
    spans = build_intervals(times, np.full(len(times), 0.98), 0.5, 60, 60, 5, 3600)
    assert len(spans) == 1
    assert spans[0].start_sec == 0 and spans[0].end_sec > 3590
