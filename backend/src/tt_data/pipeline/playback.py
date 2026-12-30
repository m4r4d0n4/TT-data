"""Ball tracking with the neural detector, or the classic one when it is unavailable."""

import logging

import cv2
import numpy as np

from . import ball, neural

logger = logging.getLogger(__name__)


def on_shirt(event, people, repeated=False):
    """Reject short tracks confined to a torso, never a reconstructed gap."""
    if event.get("estimated"):
        return False
    for joints in people:
        torso = [joints[i] for i in (5, 6, 11, 12)]
        if any(point is None for point in torso):
            continue
        hull = cv2.convexHull(np.float32(torso))
        inside = [cv2.pointPolygonTest(hull, tuple(point), False) > 0 for point in event["track"]]
        if inside[1] and (repeated or sum(inside) >= 2):
            return True
    return False


def filter_events(events, skeletons):
    if not skeletons:
        return events
    kept = []
    for event in events:
        frame = min(skeletons, key=lambda s: abs(s["time"] - event["time"]))
        # Repeated impacts at the same spot within 70 ms are often shirt details.
        repeated = "x" in event and any(
            other is not event
            and abs(other["time"] - event["time"]) < 0.07
            and abs(other["x"] - event["x"]) + abs(other["y"] - event["y"]) < 3
            for other in events
        )
        if abs(frame["time"] - event["time"]) > 0.1 or not on_shirt(
            event, frame["people"], repeated
        ):
            kept.append(event)
    return kept


def track_ball(path, table, start, end, weights, sample=None, trail=None, on_time=None):
    """Neural tracking when available; returns (bounces, whether it was used)."""
    seen = [] if trail is None else trail
    try:
        return neural.scan(path, table, start, end, weights, sample, seen, on_time=on_time), True
    except neural.Unavailable as exc:
        logger.warning("Detector neuronal no disponible, uso el clásico: %s", exc)
        # The shirt filter only makes sense for the colour-based detector.
        seen.clear()
        cb = sample if sample is not None else ((lambda t, _: on_time(t)) if on_time else None)
        return ball.scan(path, table, start, end, cb, trail), False
