"""The ball meets the racket once the bodies are known."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
import contact  # noqa: E402

FPS, COUNT = 30, 31
# A body of three bones; as in the scenes, the height is its second coordinate.
BODY = dict(
    parents=[-1, 0, 1],
    offsets=[[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    hand=2,
    racket=dict(at=[0, 16, 0], grip=[0, 0, 0], normal=[0, 0, 1]),
)
BODIES = dict(me=BODY, rival=BODY)


def scene(ball_at):
    """The near player hits at the middle, between two bounces; the hand is at 70, 300, 4."""
    still = dict(root=[[70, 4, 300]] * COUNT, turns=[[0, 0, 0, 1] * 3] * COUNT)
    path = [[70.0, 200.0, 2.0]] * COUNT
    path[15] = list(ball_at)
    return dict(
        start=10.0,
        fps=FPS,
        me="near",
        ball=[None, *path[1:]],
        players=dict(near=still, far=None),
        events=[
            dict(kind="bounce", side="near", time=10.0, at=[70, 200, 2]),
            dict(kind="hit", side="near", time=10.5, at=list(ball_at)),
            dict(kind="bounce", side="far", time=11.0, at=[70, 50, 2]),
            dict(kind="hit", side="far", time=11.0, at=[70, 0, 20]),
        ],
    )


def test_the_ball_goes_to_the_racket_and_the_bounces_stay():
    made = scene((80.0, 310.0, 30.0))
    before = [spot and list(spot) for spot in made["ball"]]
    (gap,) = contact.join(made, BODIES)
    racket = np.array([70, 300 - contact.HALF, 20])
    assert gap == pytest.approx(np.linalg.norm([80, 310, 30] - racket), abs=0.1)
    assert made["ball"][15] == pytest.approx(racket, abs=0.1)
    assert made["events"][1]["at"] == made["ball"][15]
    assert made["ball"][0] is None and made["ball"][30] == before[30]
    # Halfway to the bounce, half of the way.
    halfway = np.array(made["ball"][22]) - before[22]
    assert halfway[0] == pytest.approx(-10 * 8 / 15, abs=0.1)
    # Over the table it is never under it.
    assert min(spot[2] for spot in made["ball"][1:]) >= contact.RADIUS
    assert contact.join(made, BODIES) == [pytest.approx(0, abs=0.1)]


def test_a_ball_far_from_the_racket_is_left_alone():
    made = scene((70.0, 380.0, 20.0))
    before = [spot and list(spot) for spot in made["ball"]]
    assert contact.join(made, BODIES)[0] > contact.LIMIT
    assert made["ball"] == before
