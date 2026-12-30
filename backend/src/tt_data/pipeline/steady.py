"""Undoes the knocks of the camera, because the rest of the analysis takes it to be still.

Someone touches the tripod between two games and from there on everything is somewhere else in
the image: the table, the net, the scoreboard. Each stretch in which the camera was still is
taken to the place of the longest one.
"""

from pathlib import Path

import cv2
import numpy as np

from . import ingest
from .frames import iter_samples, read_frame

EVERY = 5.0  # seconds between the frames compared
MOVED = 8 / 1920  # of the width: less than this is noise, or a tripod that vibrates
FIRM = 3  # frames in a row in the new place, so that a passer-by does not count
SURE = 60  # points of the background that must agree
MOST = 12  # stretches: more than this is a camera in somebody's hand


def _points(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.ORB_create(3000).detectAndCompute(gray, None)


def way(before, after):
    """Homography that takes the points of one view to the other, and how many pixels they
    move; None if unclear."""
    (a, first), (b, second) = before, after
    if first is None or second is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, True).match(first, second)
    if len(pairs) < SURE:
        return None
    here = np.float32([a[p.queryIdx].pt for p in pairs])
    there = np.float32([b[p.trainIdx].pt for p in pairs])
    found, fits = cv2.findHomography(here, there, cv2.RANSAC, 2)
    if found is None or fits.sum() < SURE:
        return None
    gone = np.linalg.norm(there - here, axis=1)[fits.ravel() > 0]
    return found, float(np.median(gone))


def _corners(width, height):
    return np.float32([[0, 0], [width, 0], [0, height], [width, height]])


def _apart(before, after):
    """How far the background has gone, in pixels; None if it cannot be told."""
    found = way(before, after)
    return found and found[1]


def stretches(path: Path, every=EVERY):
    """Start of each stretch with the camera still, and some of its frames."""
    result, waiting, last = [], [], 0.0
    for t, image in iter_samples(path, every):
        width = image.shape[1]
        points = _points(image)
        if not result:
            if points[1] is not None:
                result.append(dict(start=0.0, points=points, times=[t]))
            continue
        gone = _apart(result[-1]["points"], points)
        if gone is None:
            continue
        if gone < MOVED * width:
            result[-1]["times"].append(t)
            waiting, last = [], t
            continue
        if waiting:
            near = _apart(waiting[0][1], points)
            if near is None or near >= MOVED * width:
                waiting = []  # still on the move
        waiting.append((t, points))
        if len(waiting) == FIRM:
            old, new = result[-1]["points"], waiting[0][1]
            start = _when(path, last, waiting[0][0], old, new)
            result.append(dict(start=start, points=new, times=[t for t, _ in waiting]))
            waiting, last = [], t
    return result


def _when(path, low, high, old, new):
    """Moment between two frames in which the camera is nearer its new place."""
    while high - low > 0.2:
        middle = (low + high) / 2
        image, _ = read_frame(path, middle)
        points = _points(image)
        a = _apart(old, points)
        b = _apart(new, points)
        if b is not None and (a is None or b < a):
            high = middle
        else:
            low = middle
    return high


def _scene(path, times, count=15):
    """The view without people of a stretch."""
    chosen = np.unique(np.linspace(0, len(times) - 1, count).astype(int))
    return np.median([read_frame(path, times[i])[0] for i in chosen], axis=0).astype(np.uint8)


def straighten(path: Path, progress=lambda *_: None) -> list[float]:
    """Rewrites the video as if the camera had never moved, if it did.

    Returns the start of each stretch that had to be put in its place."""
    parts = stretches(path)
    if not 1 < len(parts) <= MOST:
        return []
    progress(0.93, "Comprobando si la cámara se movió")
    scenes = [_scene(path, p["times"]) for p in parts]
    points = [_points(s) for s in scenes]
    base = max(range(len(parts)), key=lambda i: len(parts[i]["times"]))
    height, width = scenes[0].shape[:2]
    corners = _corners(width, height)
    filters, moved = [], []
    for i, part in enumerate(parts):
        if i == base:
            continue
        found = way(points[base], points[i])
        if found is None:
            return []  # better as it came than half done
        if found[1] < MOVED * width:
            continue  # it went back to its place, or never left
        seen = cv2.perspectiveTransform(corners[None], found[0])[0]
        places = ":".join(f"x{k}={x:.3f}:y{k}={y:.3f}" for k, (x, y) in enumerate(seen))
        end = parts[i + 1]["start"] if i + 1 < len(parts) else 1e9
        when = f"gte(t,{part['start']:.3f})*lt(t,{end:.3f})"
        moved.append(part["start"])
        filters.append(f"perspective={places}:interpolation=cubic:enable='{when}'")
    if not filters:
        return []
    progress(0.95, "La cámara se movió: enderezando el vídeo")
    done = path.with_name(f"{path.stem}.steady.mp4")
    ingest.filter_video(path, done, ",".join(filters))
    done.replace(path)
    return moved
