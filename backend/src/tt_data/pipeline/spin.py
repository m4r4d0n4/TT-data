"""Topspin or backspin of each stroke, from the way the ball falls before its first bounce.

The spin itself cannot be seen, but it bends the flight: topspin pushes the ball down and
backspin holds it up. The flight is fitted to the image with the spin as one more unknown.
"""

import numpy as np

from . import flight, space, strokes

# Bump when the results change so that the stored ones are made again.
VERSION = 1
GRAVITY = np.array([0.0, 0.0, -981.0])
# The push of the spin, compared with the drag: lift 1 and drag 0.45 for the same speed.
LIFT = flight.DRAG / 0.45
STEP = 0.01  # seconds
FEWEST = 4  # sights of the ball needed
FAR = 14.0  # pixels, in a 1920 wide image, from which a sight is not of this flight
# Speed of the surface of the ball over the speed of the ball: below this it is not clear.
CLEAR, UNSURE = 0.1, 0.5


def fly(start, speed, spin, times):
    """Positions at ``times``, in order. Positive spin is topspin."""
    side = np.cross(speed, [0, 0, 1.0])
    side /= np.linalg.norm(side) + 1e-9
    count = max(1, int(np.ceil(times[-1] / STEP)))
    step = times[-1] / count

    def pull(v):
        fast = np.linalg.norm(v)
        return GRAVITY - flight.DRAG * fast * v + LIFT * spin * fast * np.cross(v, side)

    points = [np.asarray(start, dtype=float)]
    for _ in range(count):
        middle = speed + pull(speed) * step / 2
        points.append(points[-1] + middle * step)
        speed = speed + pull(middle) * step
    grid, points = np.linspace(0, times[-1], count + 1), np.array(points)
    return np.stack([np.interp(times, grid, points[:, k]) for k in range(3)], axis=1)


def measure(camera, sights, start, speed, span, bounce, scale=1.0):
    """Spin of a flight and how unsure it is.

    ``sights`` are (seconds since the stroke, x, y); ``start`` and ``speed``, a first guess;
    ``span``, how long it takes to the ``bounce``.
    """
    times = sights[:, 0]

    def miss(x):
        # Start (dm), speed (m/s), spin and correction of the time of the bounce (cs).
        when = np.maximum(np.r_[times, span + x[7] * 0.01], 0.001)
        order = np.argsort(when)
        path = np.empty((len(when), 3))
        path[order] = fly(x[:3] * 10, x[3:6] * 100, x[6], when[order])
        gap = (camera.project(path[:-1]) - sights[:, 1:]) / (1.5 * scale)
        size = np.linalg.norm(gap, axis=1)
        # Sights far from the rest count less.
        gap *= np.sqrt(np.where(size < 2, 1, (4 * size - 4) / np.maximum(size, 1e-6) ** 2))[:, None]
        landing = (path[-1] - bounce) / [30, 30, 0.5]
        return np.r_[gap.ravel(), landing, x[6] / 3, x[7] / 2]

    found, _ = space.least_squares(miss, np.r_[start / 10, speed / 100, 0, 0], 40)
    rest = miss(found)
    slopes = np.array([(miss(found + 1e-4 * axis) - rest) / 1e-4 for axis in np.eye(8)])
    if not np.isfinite(slopes).all():
        return 0.0, np.inf
    doubt = np.sqrt(np.linalg.pinv(slopes @ slopes.T)[6, 6])
    return float(found[6]), float(doubt)


def name(spin, doubt):
    """``top``, ``back`` or None if it cannot be told."""
    if abs(spin) < CLEAR or doubt > UNSURE:
        return None
    return "top" if spin > 0 else "back"


def strokes_of(rally, ball, camera, scale=1.0):
    """Spin of the strokes of a rally of the plan: (time, side, name).

    The serve is left out: it bounces first on the side of who serves.
    """
    nodes, checks, result = rally["nodes"], rally["checks"], []
    points = np.array([n["at"] for n in nodes])
    times = np.array([n["time"] for n in nodes])
    pushes = np.array(rally["pushes"])
    for i in range(1, len(nodes) - 1):
        if nodes[i]["kind"] != "hit":
            continue
        kind = None
        if nodes[i + 1]["kind"] == "bounce" and checks[i] == "seen":
            start, end = times[i], times[i + 1]
            seen = ball[(ball[:, 0] > start + 0.015) & (ball[:, 0] < end - 0.01)]
            if len(seen):
                expected = camera.project(flight.along(points, times, pushes, seen[:, 0]))
                seen = seen[np.linalg.norm(expected - seen[:, 1:], axis=1) < FAR * scale]
            if len(seen) >= FEWEST:
                a, b = flight.along(points, times, pushes, start + np.array([0.005, 0.015]))
                sights = seen - [start, 0, 0]
                kind = name(
                    *measure(
                        camera, sights, points[i], (b - a) / 0.01, end - start, points[i + 1], scale
                    )
                )
        result.append((float(times[i]), nodes[i]["side"], kind))
    return result


def of_match(plan, camera, trail):
    """Spin of every stroke of the rallies that can be shown in 3D."""
    size = np.array([1, plan["width"], plan["height"]])
    ball = np.array(strokes.path_of(trail), dtype=float).reshape(-1, 3) * size
    return [
        dict(rally=rally["rally"], time=time, mine=side == rally["me"], spin=kind)
        for rally in plan["rallies"]
        for time, side, kind in strokes_of(rally, ball, camera, plan["width"] / 1920)
    ]
