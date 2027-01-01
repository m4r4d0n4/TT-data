"""COCO keypoints and projected joint angles for a user-selected frame."""

from functools import lru_cache
from threading import Lock

import numpy as np

from tt_data import device

_lock = Lock()


# The quick network for a single picture, and the best one for a whole match, with the width
# at which each looks at the image.
QUICK, BEST = ("yolo11n-pose.pt", 960), ("yolo26x-pose.pt", 960)
BATCH = 16


def _use_half() -> bool:
    return device.use_half()


def choose():
    """The best network, unless there is no GPU: it would take hours."""
    return BEST if device.has_accelerator() else QUICK


def batch_size() -> int:
    """Effective pose batch size (16 on CUDA, capped to 8 on MPS)."""
    return device.batch_size(BATCH)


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


def _extract_people(result, height: int, width: int, right: bool) -> list[dict]:
    poses = result.keypoints.data.cpu().numpy()
    return [
        describe(p, width, height, right)
        for p in poses
        if len(p) == 17 and np.count_nonzero(p[5:, 2] >= 0.5) >= 3
    ]


def estimate_batch(images, folder, right, network=QUICK):
    """Run pose estimation on a list of BGR frames in a single GPU batch."""
    if not images:
        return []
    name, width = network
    dev = device.torch_device()
    half = _use_half()
    with _lock:
        results = _load(folder / name).predict(
            list(images), verbose=False, conf=0.4, imgsz=width, half=half, device=dev
        )
        extracted = [
            _extract_people(res, img.shape[0], img.shape[1], right)
            for res, img in zip(results, images, strict=True)
        ]
        del results
        device.empty_cache()
    return extracted


def estimate(image, folder, right, network=QUICK):
    """Everybody in the image. ``folder`` is where the weights are, or will be, kept."""
    return estimate_batch([image], folder, right, network)[0]
