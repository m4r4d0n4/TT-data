"""Conservative three-frame bounce candidates for fixed cameras and white balls."""

from collections import deque
from math import hypot

import cv2
import numpy as np

from .calibration import TableCalibration, zone_of
from .occlusion import recover


def candidates(previous, frame, following, scale):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(frame, (135, 135, 135), (255, 255, 255))
    motion = cv2.subtract(gray, cv2.min(previous, following))
    mask[motion < 24] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (3 * scale <= min(w, h) and max(w, h) <= 40 * scale and max(w, h) <= 5 * min(w, h)):
            continue
        if cv2.contourArea(contour) < 0.35 * w * h:
            continue
        pad = int(14 * scale)
        region = frame[max(0, y - pad) : y + h + pad, max(0, x - pad) : x + w + pad]
        if np.mean(np.max(region, axis=2) < 75) > 0.12:
            continue
        if np.mean(np.min(region, axis=2) > 145) > 0.19:
            continue
        yield x + w / 2, y + h / 2, h / 2


def turns(before, current, after, scale):
    for x, y, r in current:
        for a, b, _ in before:
            if not (y - b > 1 * scale and hypot(x - a, y - b) < 165 * scale):
                continue
            for c, d, _ in after:
                if y - d <= 1 * scale or hypot(c - x, d - y) >= 165 * scale:
                    continue
                if (
                    max(y - b, y - d) > 80 * scale
                    or (x - a) * (c - x) <= 0
                    or abs(c - a) < 10 * scale
                ):
                    continue
                if abs(c - 2 * x + a) > max(6 * scale, 0.28 * abs(c - a)):
                    continue
                yield x, y + r, [(a, b), (x, y), (c, d)]
                return


def flight(before, current, after, scale):
    """Require motion and a near-linear continuation in three consecutive frames."""
    best = None
    for x, y, _ in current:
        for a, b, _ in before:
            speed = hypot(x - a, y - b)
            if not 6 * scale < speed < 150 * scale:
                continue
            for c, d, _ in after:
                error = hypot(a + c - 2 * x, b + d - 2 * y)
                if error < min(16 * scale, speed * 0.45) and (best is None or error < best[0]):
                    best = (error, [(a, b), (x, y), (c, d)])
    return best[1] if best else None


def scan(path, corners, start, end, sample=None, trail=None):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("No se pudo abrir el vídeo")
        w, h = int(cap.get(3)), int(cap.get(4))
        cal = TableCalibration.from_corners(corners, w, h)
        scale = w / 1920
        points = np.array(corners) * [w, h]
        left, top = np.maximum(0, points.min(axis=0) - [200 * scale, 180 * scale]).astype(int)
        right, bottom = (points.max(axis=0) + [200 * scale, 100 * scale]).astype(int)
        frames = deque(maxlen=3)
        detections = deque(maxlen=3)
        events = []
        samples = []
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        while True:
            ok, image = cap.read()
            time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or time > end:
                break
            if sample:
                sample(time, image)
            crop = image[top:bottom, left:right]
            frames.append((time, crop, cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
            if len(frames) < 3:
                continue
            blobs = list(candidates(frames[0][2], frames[1][1], frames[2][2], scale))
            detections.append(blobs if len(blobs) <= 35 else [])
            samples.append((frames[1][0], detections[-1]))
            if len(detections) < 3:
                continue
            if trail is not None:
                line = flight(*detections, scale)
                if line:
                    trail.append(
                        dict(
                            time=frames[0][0],
                            track=[(float((a + left) / w), float((b + top) / h)) for a, b in line],
                        )
                    )
            for x, y, track in turns(*detections, scale):
                patch = frames[0][1][int(y) - 15 : int(y) + 15, int(x) - 15 : int(x) + 15].astype(
                    float
                )
                if (
                    not patch.size
                    or np.mean((patch[:, :, 0] - patch[:, :, 2] > 45) & (patch[:, :, 0] > 110))
                    < 0.45
                ):
                    continue
                px, py = cal.image_to_cm([((x + left) / w, (y + top) / h)])[0]
                zone = zone_of(px, py)
                if zone:
                    events.append(
                        dict(
                            time=frames[0][0],
                            x=float(px),
                            y=float(py),
                            zone=zone,
                            track=[(float((a + left) / w), float((b + top) / h)) for a, b in track],
                        )
                    )
        for i, j, line, impact in recover(samples, scale):
            begin, finish = samples[i][0], samples[j][0]
            track = [(float((x + left) / w), float((y + top) / h)) for x, y in line]
            if impact:
                hit, x, y = impact
                at = begin + (finish - begin) * hit / (j - i)
                if any(abs(e["time"] - at) < 0.14 for e in events):
                    continue
                px, py = cal.image_to_cm([((x + left) / w, (y + top) / h)])[0]
                zone = zone_of(px, py)
                if zone is None:
                    continue
                events.append(
                    dict(time=at, x=float(px), y=float(py), zone=zone, track=track, estimated=True)
                )
            if trail is not None:
                trail.append(dict(time=begin, track=track, estimated=True))
        return sorted(events, key=lambda e: e["time"])
    finally:
        cap.release()
