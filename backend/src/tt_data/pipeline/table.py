"""Finds the table by itself, so that nobody has to mark its corners.

A network proposes where 13 points of a table are. It is right about the ones it is sure of and
wild about the rest, so what counts is which of them fit together on a real table. The white
lines of the image then set the exact place.
"""

from functools import lru_cache
from itertools import combinations
from threading import Lock

import cv2
import numpy as np

from . import space
from .calibration import (
    NET_HEIGHT_CM,
    NET_POST_OFFSET_CM,
    TABLE_CORNERS_CM,
    TABLE_LENGTH_CM,
    TABLE_WIDTH_CM,
)

SIZE = (1280, 704)  # input of the network
_X, _Y, _OUT = TABLE_WIDTH_CM, TABLE_LENGTH_CM, NET_POST_OFFSET_CM
# What the network looks for: x across, y along, z upwards. It cannot tell one end from the
# other, which does not matter here.
POINTS = np.array(
    [
        [0, _Y, 0],
        [_X, _Y, 0],
        [0, _Y / 2, 0],
        [_X, _Y / 2, 0],
        [0, 0, 0],
        [_X, 0, 0],
        [-_OUT, _Y / 2, 0],
        [_X + _OUT, _Y / 2, 0],
        [_X / 2, _Y / 2, 0],
        [-_OUT, _Y / 2, NET_HEIGHT_CM],
        [_X + _OUT, _Y / 2, NET_HEIGHT_CM],
        [_X / 2, _Y, 0],
        [_X / 2, 0, 0],
    ]
)
FLAT = [i for i, p in enumerate(POINTS) if p[2] == 0]
PEAKS, WORTH = 3, 0.15  # places considered for each point, and the least they must be worth
CLOSE = 0.012  # of the width of the image, for a point to fit
# Added confidence of the points that fit, and distance to the white lines (also of the width).
# In frames with players in the way, everything wrong failed one of the two; empty tables get 6
# to 8, and pictures without a table, 2 at most.
ENOUGH, EXACT = 5.0, 0.0006
OPTIONS = 5  # tables considered in an image
MOMENTS = 12  # frames looked at when people hide the table most of the time
_lock = Lock()


class Unavailable(RuntimeError):
    """No weights or no torch: the user marks the table."""


@lru_cache(maxsize=1)
def _load(weights):
    import torch

    return torch.export.load(weights).module()


def looker(weights):
    """The network, as a function from an image to the heat of each point.

    It is used once per match, so it stays off the graphics card, which may be busy.
    """
    if not weights.is_file():
        raise Unavailable("Falta el modelo de la mesa")
    try:
        import torch
    except ImportError as exc:
        raise Unavailable(str(exc)) from exc

    def look(image):
        rgb = cv2.cvtColor(cv2.resize(image, SIZE), cv2.COLOR_BGR2RGB) / 255.0
        rgb = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        batch = torch.from_numpy(rgb.transpose(2, 0, 1)[None].astype(np.float32))
        with _lock, torch.inference_mode():
            return _load(weights)(batch)[0].numpy()

    return look


def peaks(heat, width, height):
    """The best places for each point: (point, x, y, confidence) in pixels of the image."""
    result = []
    for i, layer in enumerate(heat):
        layer, (rows, columns) = layer.copy(), layer.shape
        for _ in range(PEAKS):
            y, x = np.unravel_index(int(layer.argmax()), layer.shape)
            if layer[y, x] < WORTH:
                break
            place = (x + 0.5) * width / columns - 0.5, (y + 0.5) * height / rows - 0.5
            result.append((i, *place, float(layer[y, x])))
            layer[max(0, y - 25) : y + 26, max(0, x - 25) : x + 26] = 0
    return result


def fit(found, width, height):
    """Corners that explain most of the points and could be those of a real table, with how
    much each can be trusted, best first."""
    flat = sorted((f for f in found if f[0] in FLAT), key=lambda f: -f[3])[:14]
    places = np.array([f[1:3] for f in flat])
    known = np.array([POINTS[f[0], :2] for f in flat])
    options = []
    for four in combinations(range(len(flat)), 4):
        chosen = [flat[k] for k in four]
        if len({f[0] for f in chosen}) < 4:
            continue
        a, b = known[list(four)], places[list(four)]
        if min(_area(a[list(t)]) for t in combinations(range(4), 3)) < 1000:
            continue  # three in a row say nothing
        if min(_area(b[list(t)]) for t in combinations(range(4), 3)) < 20 * (width / 1920) ** 2:
            continue
        way = cv2.getPerspectiveTransform(np.float32(a), np.float32(b))
        seen = cv2.perspectiveTransform(POINTS[None, :, :2].astype(float), way)[0]
        corners = cv2.perspectiveTransform(TABLE_CORNERS_CM[None], way)[0]
        if not cv2.isContourConvex(np.float32(corners)) or np.abs(corners).max() > 3 * width:
            continue
        value = _agreement(found, seen, width)
        if value >= ENOUGH:
            options.append((value, corners))
    options.sort(key=lambda o: -o[0])
    different = []
    for value, corners in options:
        if all(np.abs(corners - c).max() > CLOSE * width for _, c in different):
            different.append((value, corners))
            if len(different) == OPTIONS:
                break
    return different


def _area(triangle):
    (a, b), (c, d) = triangle[1] - triangle[0], triangle[2] - triangle[0]
    return abs(a * d - b * c) / 2


def _agreement(found, seen, width):
    """Added confidence of the points of the plane of the table that are where they should."""
    values = {}
    for i, x, y, sure in found:
        if i in FLAT:
            gap = np.hypot(x - seen[i, 0], y - seen[i, 1]) / (CLOSE * width)
            values[i] = max(values.get(i, 0.0), sure * max(0.0, 1 - gap**2))
    return sum(values.values())


def find(image, look):
    """Corners, far end first, and feet of the net, normalised; None if there is no clear table.

    ``look`` gives the heat of each point in an image.
    """
    height, width = image.shape[:2]
    size = np.array([width, height])
    for option in fit(peaks(look(image), width, height), width, height):
        trust, corners = option
        try:
            camera = space.refine(
                space.locate(corners / size, None, width, height), image, corners / size
            )
        except ValueError:
            continue  # no real table looks like that
        if camera.error <= EXACT * width:
            break
    else:
        return None
    ends = POINTS[[4, 5, 1, 0]]
    if camera.position[1] < _Y / 2:
        ends = ends[[2, 3, 0, 1]]  # the far end is the one away from the camera
    posts = np.array([[0, _Y / 2, 0], [_X, _Y / 2, 0]])
    return dict(
        corners=(camera.project(ends) / size).tolist(),
        posts=(camera.project(posts) / size).tolist(),
        trust=round(trust, 2),
        error=round(camera.error / width, 5),
    )


def search(path, look):
    """The table of a video. Two moments have to agree if the empty scene is not clear."""
    found = find(space.background(path), look)
    if found:
        return found
    seen = []
    for image in space.moments(path, MOMENTS):
        found = find(image, look)
        if not found:
            continue
        for other in seen:
            if np.abs(np.subtract(found["corners"], other["corners"])).max() < CLOSE / 2:
                return min(found, other, key=lambda f: f["error"])
        seen.append(found)
    return None
