"""Topspin or backspin of each stroke, from the way the ball falls before its first bounce.

The spin itself cannot be seen, but it bends the flight: topspin pushes the ball down and
backspin holds it up. The flight is fitted to the image with the spin as one more unknown.
"""

import json
import uuid
from bisect import bisect_left
from pathlib import Path

import numpy as np

from . import flight, report, space, spin_pose, spin_v2, story, strokes

# Bump VERSION when 3D scene spins (of_match) change; STORY_VERSION for spins.json (v3 cascade).
VERSION = 1
STORY_VERSION = 3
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


def _clean_segment(ball, camera, points, times, pushes, start, end, scale):
    if end - start <= 0.025:
        return np.empty((0, 3))
    seen = ball[(ball[:, 0] > start + 0.015) & (ball[:, 0] < end - 0.01)]
    if not len(seen):
        return seen
    expected = camera.project(flight.along(points, times, pushes, seen[:, 0]))
    return seen[np.linalg.norm(expected - seen[:, 1:], axis=1) < FAR * scale]


def _story_rally(
    index,
    stories,
    winner,
    side,
    ball,
    camera,
    scale,
    weights_path=None,
    *,
    poses=None,
    pose_times=None,
    size_xy=None,
    pose_weights=None,
):
    """Spin of every stroke (and serve) in one rally of ``story.json``."""
    if winner == "none":
        return []
    tale, _ = story.pick(stories, report.end_of(winner, side))
    if not tale or tale["checks"].count("wrong") > 0.45 * len(tale["checks"]):
        return []

    nodes, checks = tale["nodes"], tale["checks"]
    points = np.array([n["at"] for n in nodes])
    times = np.array([n["time"] for n in nodes])
    pushes = np.array(tale["pushes"])
    cam_pos_rh = spin_v2.world_to_rh(camera.position)
    sigma_rad = float(1.5 * scale / camera.focal)

    entries: list[dict] = []
    entry_meta: list[tuple[float, str]] = []
    v2_indices: list[int] = []
    v2_strokes: list[spin_v2.CanonicalStroke] = []

    for i in range(len(nodes) - 1):
        ev = nodes[i].get("event") or nodes[i].get("kind")
        ev1 = nodes[i + 1].get("event") or nodes[i + 1].get("kind")
        if ev == "hit" and ev1 == "bounce":
            i_hit, i_start, i_bounce, is_serve = i, i, i + 1, False
        elif (
            ev == "serve"
            and i + 2 < len(nodes)
            and ev1 == "own"
            and (nodes[i + 2].get("event") or nodes[i + 2].get("kind")) == "bounce"
        ):
            i_hit, i_start, i_bounce, is_serve = i, i + 1, i + 2, True
        else:
            continue

        t0, tb = float(times[i_start]), float(times[i_bounce])
        t_next = float(times[i_bounce + 1]) if i_bounce + 1 < len(nodes) else tb
        pre_s = _clean_segment(ball, camera, points, times, pushes, t0, tb, scale)
        post_s = _clean_segment(ball, camera, points, times, pushes, tb, t_next, scale)

        entry = dict(
            rally=index,
            time=float(times[i_hit]),
            mine=nodes[i_hit]["side"] == side,
            spin=None,
        )
        pos = len(entries)
        entries.append(entry)
        entry_meta.append((float(times[i_hit]), nodes[i_hit]["side"]))

        # Prefer bounce-anchored 3D Physics v2 / Hybrid whenever pre + post detections exist.
        if (
            tb - t0 >= 0.08
            and t_next - tb >= 0.03
            and len(pre_s) >= 2
            and len(post_s) >= 2
            and len(pre_s) + len(post_s) >= 5
        ):
            start_rh = spin_v2.world_to_rh(points[i_start])
            bounce_rh = spin_v2.world_to_rh(points[i_bounce])
            flight_xy = bounce_rh[:2] - start_rh[:2]
            if np.linalg.norm(flight_xy) >= 10.0:
                both = np.vstack([pre_s, post_s])
                is_post = np.r_[np.zeros(len(pre_s), dtype=bool), np.ones(len(post_s), dtype=bool)]
                flat = (camera.straighten(both[:, 1:]) - camera.centre) / camera.focal
                cam_rays = np.c_[flat, np.ones(len(flat))] @ camera.rotation
                cam_rays = cam_rays / np.linalg.norm(cam_rays, axis=1, keepdims=True)
                cam_c, rays_c = spin_v2.canonicalize_rays(
                    cam_pos_rh, spin_v2.world_to_rh(cam_rays), bounce_rh[:2], flight_xy
                )
                v2_indices.append(pos)
                v2_strokes.append(
                    spin_v2.CanonicalStroke(
                        cam_pos=cam_c,
                        rays=rays_c,
                        dt=both[:, 0] - tb,
                        is_post=is_post,
                        sigma_rad=sigma_rad,
                        is_serve=is_serve,
                    )
                )
                continue

        # Pre-bounce fallback for rally shots without post-bounce sightings (e.g. clean winners).
        if not is_serve and checks[i_hit] == "seen" and len(pre_s) >= FEWEST:
            a, b = flight.along(points, times, pushes, t0 + np.array([0.005, 0.015]))
            sights = pre_s - [t0, 0, 0]
            entry["spin"] = name(
                *measure(
                    camera,
                    sights,
                    points[i_start],
                    (b - a) / 0.01,
                    tb - t0,
                    points[i_bounce],
                    scale,
                )
            )

    if v2_strokes:
        v2_preds = spin_v2.estimate_many(v2_strokes, weights_path=weights_path)
        for pos, pred in zip(v2_indices, v2_preds, strict=True):
            entries[pos]["spin"] = pred

    # Phase 2 cascade fallback: 2D hitting-arm pose kinematics when trajectory was uncertain/short.
    if pose_weights is not None and poses and pose_times is not None and size_xy is not None:
        from . import scenes

        missing = [k for k, e in enumerate(entries) if e["spin"] is None]
        pose_idx: list[int] = []
        pose_feats: list[np.ndarray] = []
        width_i, height_i = int(size_xy[0]), int(size_xy[1])
        for k in missing:
            t_hit, hitter_side = entry_meta[k]
            lo = bisect_left(pose_times, t_hit - 0.5)
            hi = bisect_left(pose_times, t_hit + 0.5)
            track = scenes.follow(poses[lo:hi], camera, size_xy, hitter_side)
            vec = spin_pose.extract_pose_kinematics(track, t_hit, width_i, height_i)
            if vec is not None:
                pose_idx.append(k)
                pose_feats.append(vec)
        if pose_feats:
            preds = spin_pose.estimate_many(pose_feats, pose_weights)
            for k, pred in zip(pose_idx, preds, strict=True):
                entries[k]["spin"] = pred

    return entries


def _weights_for(folder: Path | None) -> Path | None:
    if folder is None:
        return None
    candidate = folder.parent.parent / "tools" / "spin_dl" / "bigru_best.pt"
    return candidate if candidate.is_file() else None


def _pose_weights_for(folder: Path | None) -> Path | None:
    if folder is None:
        return None
    candidate = folder.parent.parent / "tools" / "spin_dl" / "pose_spin.npz"
    return candidate if candidate.is_file() else None


def of_story(told, data, results, width, height, weights_path=None, pose_weights=None):
    """Spin of every rally stroke and serve directly from ``story.json``."""
    if not told or not told.get("camera") or not told.get("rallies"):
        return []
    camera = story.camera_from(told["camera"])
    size = np.array([1, width, height])
    size_xy = np.array([width, height], dtype=float)
    ball = np.array(strokes.path_of(data.get("trail", ())), dtype=float).reshape(-1, 3) * size
    sides = data["sides"]
    poses = data.get("poses") or []
    pose_times = [p["time"] for p in poses] if poses else None
    scale = width / 1920
    found = []
    for index, stories in enumerate(told["rallies"]):
        found.extend(
            _story_rally(
                index,
                stories,
                results[index][0],
                sides[index],
                ball,
                camera,
                scale,
                weights_path,
                poses=poses,
                pose_times=pose_times,
                size_xy=size_xy,
                pose_weights=pose_weights,
            )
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
    weights_path = _weights_for(folder)
    pose_weights = _pose_weights_for(folder)
    base_mode = "hybrid" if spin_v2.has_model(weights_path) else "physics"
    has_pose = spin_pose.has_model(pose_weights)
    mode = f"{base_mode}+pose" if has_pose else base_mode
    cached = {}
    try:
        saved = json.loads(spins_path.read_text(encoding="utf-8"))
        if (
            isinstance(saved, dict)
            and saved.get("version") == STORY_VERSION
            and saved.get("mode") == mode
            and saved.get("story") == wanted
            and isinstance(saved.get("rallies"), dict)
        ):
            cached = saved["rallies"]
    except (OSError, ValueError, TypeError):
        pass

    camera = None
    ball = None
    poses = None
    pose_times = None
    size_xy = np.array([width, height], dtype=float)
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
                poses = data.get("poses") or []
                pose_times = [p["time"] for p in poses] if poses else None
            rally_spins = _story_rally(
                index,
                told["rallies"][index],
                winner,
                side,
                ball,
                camera,
                scale,
                weights_path,
                poses=poses,
                pose_times=pose_times,
                size_xy=size_xy,
                pose_weights=pose_weights if has_pose else None,
            )
            dirty = True
        updated[str(index)] = dict(key=key, strokes=rally_spins)
        found.extend(rally_spins)

    if dirty and folder.is_dir():
        tmp = spins_path.with_name(uuid.uuid4().hex + ".tmp")
        try:
            payload = dict(version=STORY_VERSION, mode=mode, story=wanted, rallies=updated)
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp.replace(spins_path)
        except OSError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    return found
