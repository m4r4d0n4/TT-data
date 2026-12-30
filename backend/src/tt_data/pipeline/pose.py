"""COCO keypoints and projected joint angles for a user-selected frame."""

from functools import lru_cache
from threading import Lock

import numpy as np

_lock = Lock()


# The quick network for a single picture, and the best one for a whole match, with the width
# at which each looks at the image.
QUICK, BEST = ("yolo11n-pose.pt", 960), ("yolo26x-pose.pt", 1280)


def choose():
    """The best network, unless there is no GPU: it would take hours."""
    try:
        import torch

        return BEST if torch.cuda.is_available() else QUICK
    except ImportError:
        return QUICK


@lru_cache(maxsize=2)
def _load(weights):
    from ultralytics import YOLO

    weights.parent.mkdir(parents=True, exist_ok=True)
    return YOLO(str(weights))


def angle(points, a, b, c):
    if any(points[i][2] < 0.5 for i in (a, b, c)):
        return None
    u, v = points[[a, c], :2] - points[b, :2]
    length = np.linalg.norm(u) * np.linalg.norm(v)
    if length < 1:
        return None
    return round(float(np.degrees(np.arccos(np.clip(u @ v / length, -1, 1)))))


def describe(points, width, height, right):
    offset = int(right)
    return {
        "joints": [
            [float(x / width), float(y / height)] if conf >= 0.5 else None for x, y, conf in points
        ],
        "elbow": angle(points, 5 + offset, 7 + offset, 9 + offset),
        "leftKnee": angle(points, 11, 13, 15),
        "rightKnee": angle(points, 12, 14, 16),
    }


def estimate(image, folder, right, network=QUICK):
    """Everybody in the image. ``folder`` is where the weights are, or will be, kept."""
    name, width = network
    with _lock:
        result = _load(folder / name).predict(image, verbose=False, conf=0.4, imgsz=width)[0]
        poses = result.keypoints.data.cpu().numpy()
    h, w = image.shape[:2]
    return [
        describe(p, w, h, right)
        for p in poses
        if len(p) == 17 and np.count_nonzero(p[5:, 2] >= 0.5) >= 3
    ]
