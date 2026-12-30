"""Topspin or backspin of each stroke, from the way the ball falls before its first bounce.

The spin itself cannot be seen, but it bends the flight: topspin pushes the ball down and
backspin holds it up. The flight is fitted to the image with the spin as one more unknown.
"""

import json
import uuid
from pathlib import Path

import numpy as np

from . import flight, report, space, story, strokes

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


def _is_rally_hit(node):
    if "event" in node:
        return node["event"] == "hit"
    return node.get("kind") == "hit"


def _is_bounce(node):
    return (node.get("kind") or node.get("event")) == "bounce"


def strokes_of(rally, ball, camera, scale=1.0):
    """Spin of the strokes of a rally of the plan or story: (time, side, name).

    The serve is left out: it bounces first on the side of who serves.
    """
    nodes, checks, result = rally["nodes"], rally["checks"], []
    points = np.array([n["at"] for n in nodes])
    times = np.array([n["time"] for n in nodes])
    pushes = np.array(rally["pushes"])
    for i in range(1, len(nodes) - 1):
        if not _is_rally_hit(nodes[i]):
            continue
        kind = None
        if _is_bounce(nodes[i + 1]) and checks[i] == "seen":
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


def _story_rally(index, stories, winner, side, ball, camera, scale):
    """Spin of every stroke in one rally of ``story.json``."""
    if winner == "none":
        return []
    tale, _ = story.pick(stories, report.end_of(winner, side))
    if not tale or tale["checks"].count("wrong") > 0.45 * len(tale["checks"]):
        return []
    return [
        dict(rally=index, time=time, mine=hitter == side, spin=kind)
        for time, hitter, kind in strokes_of(tale, ball, camera, scale)
    ]


def of_story(told, data, results, width, height):
    """Spin of every rally stroke directly from ``story.json``, without needing 3D scenes."""
    if not told or not told.get("camera") or not told.get("rallies"):
        return []
    camera = story.camera_from(told["camera"])
    size = np.array([1, width, height])
    ball = np.array(strokes.path_of(data.get("trail", ())), dtype=float).reshape(-1, 3) * size
    sides = data["sides"]
    scale = width / 1920
    found = []
    for index, stories in enumerate(told["rallies"]):
        found.extend(
            _story_rally(index, stories, results[index][0], sides[index], ball, camera, scale)
        )
    return found


def load_or_compute(folder, told, data, results, width, height):
    """Load per-rally cached spins from ``spins.json``, recomputing only changed rallies."""
    if not told or not told.get("camera") or not told.get("rallies"):
        return []
    folder = Path(folder)
    wanted = told.get("signature")
    sides = data.get("sides", ())
    count = min(len(told["rallies"]), len(results), len(sides))
    spins_path = folder / "spins.json"
    cached = {}
    try:
        saved = json.loads(spins_path.read_text(encoding="utf-8"))
        if (
            isinstance(saved, dict)
            and saved.get("version") == VERSION
            and saved.get("story") == wanted
            and isinstance(saved.get("rallies"), dict)
        ):
            cached = saved["rallies"]
    except (OSError, ValueError, TypeError):
        pass

    camera = None
    ball = None
    scale = width / 1920
    updated = {}
    found = []
    dirty = len(cached) != count
    for index in range(count):
        winner, side = results[index][0], sides[index]
        key = [report.end_of(winner, side) if winner != "none" else None, side]
        entry = cached.get(str(index))
        if (
            isinstance(entry, dict)
            and entry.get("key") == key
            and isinstance(entry.get("strokes"), list)
        ):
            rally_spins = entry["strokes"]
        else:
            if camera is None:
                camera = story.camera_from(told["camera"])
                size = np.array([1, width, height])
                raw = strokes.path_of(data.get("trail", ()))
                ball = np.array(raw, dtype=float).reshape(-1, 3) * size
            rally_spins = _story_rally(
                index, told["rallies"][index], winner, side, ball, camera, scale
            )
            dirty = True
        updated[str(index)] = dict(key=key, strokes=rally_spins)
        found.extend(rally_spins)

    if dirty and folder.is_dir():
        tmp = spins_path.with_name(uuid.uuid4().hex + ".tmp")
        try:
            payload = dict(version=VERSION, story=wanted, rallies=updated)
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp.replace(spins_path)
        except OSError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    return found
