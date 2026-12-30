"""Forehand or backhand, from how the racket arm moves around the hit.

A small forest of decision trees, learnt with ``scripts/train_gesture.py`` from strokes that were
checked one by one. It is stored as plain arrays, so nothing else is needed to use it.
"""

from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_suffix(".npz")
ASPECT = 16 / 9
MOMENTS = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2])  # seconds from the hit
BLUR = 0.07  # each moment is an average of the poses this close
SHOULDERS, HIPS = [5, 6], [11, 12]
ARM = {"right": (8, 10), "left": (7, 9)}


def track(poses, times, person, time):
    """The same person in the poses around a hit: rows of time and joints, scaled to the torso."""
    known = np.array([[np.nan] * 2 if j is None else j for j in person], float) * [ASPECT, 1]
    middle, size = known[SHOULDERS].mean(axis=0), torso(known)
    found = []
    for frame in poses[bisect_left(times, time - 0.5) : bisect_left(times, time + 0.4)]:
        best = None
        for joints in frame["people"]:
            if joints[5] is None or joints[6] is None:
                continue
            points = np.array([[np.nan] * 2 if j is None else j for j in joints], float)
            points *= [ASPECT, 1]
            gap = np.linalg.norm(points[SHOULDERS].mean(axis=0) - middle)
            if gap < 1.6 * size and (best is None or gap < best[0]):
                best = gap, points
        if best:
            found.append((frame["time"] - time, best[1]))
    return found


def torso(points):
    length = np.linalg.norm(points[SHOULDERS].mean(axis=0) - np.nanmean(points[HIPS], axis=0))
    if np.isnan(length):
        length = 1.3 * np.linalg.norm(points[5] - points[6])
    return max(float(length), 0.02)


def features(found, ball, side, hand, shift=0.0):
    """Position of the elbow and wrist of the racket along the stroke, and that of the ball.

    Everything is seen from behind the player and as if right-handed.
    """
    if not found:
        return None
    times = np.array([t for t, _ in found])
    joints = np.array([p for _, p in found])
    size = np.median([torso(p) for p in joints])
    middles = joints[:, SHOULDERS].mean(axis=1)
    way = (1 if side == "near" else -1) * (1 if hand == "right" else -1)
    turn = np.array([way, 1])
    around = (joints - middles[:, None]) / size * turn
    elbow, wrist = ARM[hand]
    # A hidden wrist is in front of the body, or the camera would see it. A hidden elbow is
    # half way to the wrist.
    shoulder = around[:, 6 if hand == "right" else 5]
    front = np.c_[np.zeros(len(around)), around[:, elbow, 1]]
    for joint, guess in (
        (elbow, (shoulder + around[:, wrist]) / 2),
        (wrist, front),
    ):
        hidden = np.isnan(around[:, joint, 0])
        around[hidden, joint] = guess[hidden]
    values = []
    for joint in ARM[hand]:
        seen = ~np.isnan(around[:, joint, 0])
        if not seen.any():
            return None
        gaps = times[seen][:, None] - MOMENTS - shift
        weight = np.exp(-((gaps / BLUR) ** 2) / 2) + 1e-6 * np.exp(-5 * np.abs(gaps))
        values.append((weight.T @ around[seen, joint] / weight.sum(axis=0)[:, None]).ravel())
    here = (np.array(ball) * [ASPECT, 1] - middles[np.abs(times).argmin()]) / size * turn
    width = np.median(np.abs(around[:, 6, 0] - around[:, 5, 0]))
    return np.r_[np.concatenate(values), np.clip(here, -3, 3), width]


@lru_cache(maxsize=1)
def _forest():
    with np.load(MODEL) as kept:
        return {name: kept[name] for name in kept.files}


def forehand(values):
    """Probability of a forehand."""
    forest = _forest()
    node = forest["roots"].copy()
    while True:
        column = forest["column"][node]
        inner = column >= 0
        if not inner.any():
            return float(forest["share"][node].mean())
        low = values[np.maximum(column, 0)] <= forest["limit"][node]
        node = np.where(inner, np.where(low, forest["low"][node], forest["high"][node]), node)
