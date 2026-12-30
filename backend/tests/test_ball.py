import cv2
import numpy as np

from tt_data.pipeline.ball import candidates, turns


def test_direction_and_continuity():
    before = [(10, 30, 5)]
    middle = [(35, 50, 5)]
    assert list(turns(before, middle, [(60, 35, 5)], 1))[0][:2] == (35, 55)
    for after in ([], [(60, 65, 5)], [(10, 30, 5)], [(60, -55, 5)]):
        assert not list(turns(before, middle, after, 1))


def test_white_ball_and_static_marking():
    frame = np.full((100, 100, 3), (170, 90, 60), dtype=np.uint8)
    background = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cv2.circle(frame, (50, 50), 6, (240, 240, 240), -1)
    static = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    assert not list(candidates(static, frame, static, 1))
    assert len(list(candidates(background, frame, background, 1))) == 1
    frame[:] = 0
    cv2.circle(frame, (50, 50), 6, (240, 240, 240), -1)
    assert not list(candidates(background, frame, background, 1))
