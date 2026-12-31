"""Rallies in 3D: what the ball does and what is known of each player.

This part runs without the GPU, in a process of its own (``python -m tt_data.pipeline.scenes
job.json``). The bodies are added by ``workers/bodies.py``, which needs another environment,
from the plan made here. Everything is kept in the folder ``scenes`` of the match:

- ``index.json``: which rallies can be shown and, if not, why; and the spin of the strokes.
- ``plan.json``: what the worker needs for each rally.
- ``gaps.json``: the same for the time between rallies, when only the players move.
- ``bodies.json``: shape of both players, common to all the rallies.
- ``<rally>.json``: a finished rally, or a gap from 1000 on. ``<rally>.skip`` if the bodies
  could not be followed. ``<rally>.racket`` once ``workers/rackets.py`` has corrected it.
"""

import json
import sys
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

from . import flight, report, space, spin, story
from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM

# Bump when the results change so that the stored scenes are made again.
VERSION = 3
# Share of flights that do not fit the image, from which a rally is doubtful or not shown.
DOUBTFUL, USELESS = 0.2, 0.45
TORSO = 48.0  # cm between the middle of the shoulders and that of the hips
LOW, HIGH = 15.0, 110.0  # cm over the table where the shoulders of a player can be
LEAD = 0.25  # seconds shown before the first and after the last node
RATE = 31  # at most this many frames per second
# Between rallies, frames per second, longest piece in seconds and number of the first one.
CALM, PIECE, GAP = 10, 20.0, 1000


def signature(story_signature):
    return json.dumps([VERSION, story_signature])


def read(folder, wanted):
    """What can be shown in 3D, or None if it has not been worked out yet."""
    try:
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return index if index.get("signature") == wanted and "gaps" in index else None


def spun(index):
    """The spin of the strokes has been worked out."""
    return index.get("spins", {}).get("version") == spin.VERSION


def finished(folder):
    """Rallies and gaps ready to be shown."""
    return {int(f.stem) for f in folder.glob("*.json") if f.stem.isdigit()}


def ball_ready(index: dict) -> list[int]:
    """Sorted rally indices with a ball-only 3D scene available in ``plan.json``."""
    return sorted(
        int(r["rally"]) for r in (index.get("rallies") or ()) if r.get("quality") != "none"
    )


def ball_scene(folder: Path, rally: int) -> dict | None:
    """Return one rally's ball-only 3D scene from ``plan.json`` (or ``gaps.json``)."""
    source = folder / ("gaps.json" if rally >= GAP else "plan.json")
    if not source.is_file():
        return None
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for entry in raw.get("rallies") or ():
        if entry.get("rally") == rally and isinstance(entry.get("scene"), dict):
            return dict(entry["scene"], players={})
    return None


def pending(folder, index, later=(), *, include_gaps=True):
    """What the worker still has to do: rallies, then gaps (optional), then ``later``."""
    done = finished(folder) | {int(f.stem) for f in folder.glob("*.skip")}
    wanted = [r["rally"] for r in index["rallies"] if r["quality"] != "none"]
    if include_gaps:
        wanted += [g["rally"] for g in index["gaps"]]
    return sorted((n for n in wanted if n not in done), key=lambda n: (n in later, n))


def loose(folder):
    """Finished rallies whose rackets have not been looked for in the video."""
    done = {int(f.stem) for f in folder.glob("*.racket")}
    return sorted(n for n in finished(folder) if n < GAP and n not in done)


def whereabouts(joints, camera, size):
    """Rough position in the world of somebody, from the feet or from the size."""
    points = [None if j is None else np.array(j) * size for j in joints]
    shoulders, hips = (
        [points[i] for i in pair if points[i] is not None] for pair in ((5, 6), (11, 12))
    )
    if not shoulders:
        return None
    ankles = [points[i] for i in (15, 16)]
    if all(a is not None for a in ankles):
        spot = camera.meet(np.mean(ankles, axis=0), 2, space.FLOOR + 8)
        if spot is not None:
            return spot
    top = np.mean(shoulders, axis=0)
    if hips:
        length = np.linalg.norm(top - np.mean(hips, axis=0))
    elif len(shoulders) == 2:
        length = 1.3 * np.linalg.norm(shoulders[0] - shoulders[1])
    else:
        return None
    if length < 3:
        return None
    way = camera.ray(top)
    spot = camera.position + way * camera.focal * TORSO / length
    # Whoever crouches looks smaller, as if far away: from above, that is under the floor.
    if abs(way[2]) > 0.05 and not LOW <= spot[2] <= HIGH:
        spot = camera.meet(top, 2, LOW if spot[2] < LOW else HIGH)
    return spot


def follow(frames, camera, size, side):
    """The player at one end in every frame: (time, joints), skipping who only watches."""
    options = []
    for frame in frames:
        found = []
        for joints in frame["people"]:
            spot = whereabouts(joints, camera, size)
            if spot is None:
                continue
            behind = spot[1] - TABLE_LENGTH_CM if side == "near" else -spot[1]
            aside = abs(spot[0] - TABLE_WIDTH_CM / 2)
            if -90 < behind < 420 and aside < 260:
                cost = aside / 120 + max(0, -behind) / 60 + max(0, behind - 150) / 120
                found.append((cost, spot[:2], joints))
        if found:
            options.append((frame["time"], found))
    if not options:
        return []
    # Cheapest path: players do not jump from one place to another.
    totals, origins = [np.array([c for c, *_ in options[0][1]])], []
    for (before, a), (time, b) in zip(options, options[1:], strict=False):
        reach = 60 + 500 * (time - before)
        steps = np.array([[np.linalg.norm(p[1] - q[1]) / reach for p in a] for q in b])
        whole = totals[-1][None] + 3 * np.maximum(0, steps - 0.3)
        origins.append(whole.argmin(axis=1))
        totals.append(whole.min(axis=1) + [c for c, *_ in b])
    pick = int(totals[-1].argmin())
    path = [pick]
    for origin in reversed(origins):
        pick = int(origin[pick])
        path.append(pick)
    return [(t, found[k][2]) for (t, found), k in zip(options, reversed(path), strict=True)]


def plan(index, data, camera, size, told):
    """One rally: flight of the ball and sightings of both players, or why it is not possible.

    ``told`` is the story of the rally, None if there is not one.
    """
    rally = data["rallies"][index]
    if told is None:
        return dict(rally=index, quality="none", reason="Se ve muy poco la bola")
    path, checks = story.unpack(told), told["checks"]
    times = [p["time"] for p in data["poses"]]

    def around(start, end):
        return data["poses"][bisect_left(times, start) : bisect_left(times, end)]

    whole = around(rally["start"] - 1, rally["end"] + 1)
    people = {side: follow(whole, camera, size, side) for side in ("near", "far")}
    wrong = checks.count("wrong") / len(checks)
    if wrong > USELESS or checks.count("seen") < 2:
        return dict(rally=index, quality="none", reason="La bola no se sigue bien")
    start, end = path.times[0] - LEAD, path.times[-1] + LEAD
    people = {
        side: [(t, j) for t, j in seen if start - 0.2 <= t < end + 0.2]
        for side, seen in people.items()
    }
    if any(len(seen) < 5 for seen in people.values()):
        return dict(rally=index, quality="none", reason="No se ve a los dos jugadores")
    faces = path.faces()
    shaky = wrong > DOUBTFUL
    return dict(
        rally=index,
        quality="doubtful" if shaky else "good",
        start=max(0.0, float(start)),
        end=float(end),
        me=data["sides"][index],
        nodes=[
            dict(
                kind=node.kind,
                side=node.side,
                time=round(float(t), 3),
                at=np.round(p, 1).tolist(),
                face=np.round(faces[i], 3).tolist() if i in faces else None,
            )
            for i, (node, t, p) in enumerate(zip(path.nodes, path.times, path.points, strict=True))
        ],
        checks=checks,
        pushes=np.round(path.pushes, 2).tolist(),
        people={side: _flat(seen, camera, size) for side, seen in people.items()},
    )


def _flat(seen, camera, size):
    """Joints in pixels, as seen by a lens that does not bend the image."""
    result = []
    for time, joints in seen:
        known = [i for i, j in enumerate(joints) if j is not None]
        flat = camera.straighten(np.array([joints[i] for i in known]) * size)
        points = [None] * len(joints)
        for i, p in zip(known, flat, strict=True):
            points[i] = [round(float(p[0]), 1), round(float(p[1]), 1)]
        result.append(dict(time=time, joints=points))
    return result


def ball_track(made, times):
    """Position of the ball at those instants, None before and after its flight."""
    nodes = made["nodes"]
    at = flight.along(
        np.array([n["at"] for n in nodes]),
        np.array([n["time"] for n in nodes]),
        np.array(made["pushes"]),
        np.asarray(times),
    )
    first, last = nodes[0]["time"], nodes[-1]["time"]
    return [
        np.round(p, 1).tolist() if first <= t <= last else None
        for t, p in zip(times, at, strict=True)
    ]


def gaps(shown, sides, serves, duration):
    """Pieces of the match outside the rallies in 3D: (start, end, end of the table of ``me``)."""
    # The players change ends some time between two rallies.
    changes = [
        ((serves[i] + serves[i + 1]) / 2, sides[i + 1])
        for i in range(len(sides) - 1)
        if sides[i] != sides[i + 1]
    ]
    edges = [(0.0, 0.0), *sorted((r["start"], r["end"]) for r in shown), (duration, duration)]
    result = []
    for (_, free), (busy, _) in zip(edges, edges[1:], strict=False):
        cuts = [free, *(t for t, _ in changes if free < t < busy), busy]
        for start, end in zip(cuts, cuts[1:], strict=False):
            if end - start < 0.3:
                continue
            me = next((side for t, side in reversed(changes) if start >= t), sides[0])
            for edge in np.linspace(start, end, int(np.ceil((end - start) / PIECE)) + 1)[:-1]:
                size = (end - start) / np.ceil((end - start) / PIECE)
                result.append((float(edge), float(edge + size), me))
    return result


def planned(folder):
    """The stored plan and its camera."""
    made = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    return made, story.camera_from(made["camera"])


def twist(folder, data):
    """Add the spin of the strokes to the index."""
    made, camera = planned(folder)
    found = dict(version=spin.VERSION, strokes=spin.of_match(made, camera, data["trail"]))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    _write(folder / "index.json", index | dict(spins=found))


def fill(folder, data):
    """Prepare the time between the rallies of ``plan.json``."""
    made, camera = planned(folder)
    seen, size = made["camera"], np.array([made["width"], made["height"]])
    fps, step = made["fps"], max(1, round(made["fps"] / CALM))
    capture = cv2.VideoCapture(made["video"])
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    times = [p["time"] for p in data["poses"]]
    serves = [r["serve"] for r in data["rallies"]]
    pieces = []
    spans = gaps(made["rallies"], data["sides"], serves, (total - 1) / fps)
    for number, (start, end, me) in enumerate(spans, GAP):
        inside = data["poses"][bisect_left(times, start - 0.3) : bisect_left(times, end + 0.3)]
        people = {side: follow(inside, camera, size, side) for side in ("near", "far")}
        frames = list(range(round(start * fps), min(total, round(end * fps) + 1), step))
        pieces.append(
            dict(
                rally=number,
                me=me,
                frames=frames,
                nodes=[],
                checks=[],
                people={side: _flat(p, camera, size) for side, p in people.items()},
                scene=dict(
                    fps=fps / step,
                    start=round(frames[0] / fps, 4),
                    end=round(end, 4),
                    me=me,
                    quality="gap",
                    ball=[],
                    events=[],
                    flights=[],
                    camera={k: seen[k] for k in ("position", "forward", "fov")},
                ),
            )
        )
    _write(folder / "gaps.json", dict(rallies=pieces))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    spans = {r["rally"]: (r["scene"]["start"], r["scene"]["end"]) for r in made["rallies"]}
    for rally in index["rallies"]:
        rally["start"], rally["end"] = spans.get(rally["rally"], (None, None))
    index["gaps"] = [
        dict(rally=g["rally"], start=g["scene"]["start"], end=g["scene"]["end"]) for g in pieces
    ]
    # Written last: with it, the plan is complete.
    _write(folder / "index.json", index)


def describe_camera(camera, size):
    return story.describe_camera(camera) | dict(
        position=camera.position.round(1).tolist(),
        forward=camera.rotation[2].round(4).tolist(),
        fov=float(np.degrees(2 * np.arctan(size[1] / 2 / camera.focal))),
    )


def _write(file, value):
    draft = file.with_suffix(".tmp")
    draft.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
    draft.replace(file)


def prepare(job, progress=lambda share: None):
    """Work out every rally of a match and leave it ready for the worker."""
    folder, video = Path(job["folder"]), job["video"]
    base = json.loads((folder.parent / "analysis.json").read_text(encoding="utf-8"))
    extra = json.loads((folder.parent / "strokes.json").read_text(encoding="utf-8"))
    data = base | extra
    try:
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        index = {}
    if index.get("signature") == job["signature"]:
        if "gaps" not in index:
            fill(folder, data)
        if not spun(index):
            twist(folder, data)
        return  # the rallies themselves are ready
    folder.mkdir(exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    capture = cv2.VideoCapture(video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    size = np.array([capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    capture.release()
    kept = story.read(folder.parent, job["story"])
    camera = story.camera_from(kept["camera"])
    sides = data["sides"]
    known = [winner for winner, _ in report.outcomes(data, job["points"])]
    step = int(np.ceil(fps / RATE))
    made = []
    for index in range(len(data["rallies"])):
        told, _ = story.pick(kept["rallies"][index], report.end_of(known[index], sides[index]))
        made.append(plan(index, data, camera, size, told))
        progress((index + 1) / len(data["rallies"]))
    shown = [rally for rally in made if rally["quality"] != "none"]
    for rally in shown:
        first = round(rally["start"] * fps)
        frames = [n for n in range(first, round(rally["end"] * fps) + 1, step) if n < total]
        rally["frames"] = frames
        rally["scene"] = dict(
            fps=fps / step,
            start=round(frames[0] / fps, 4),
            end=round(frames[-1] / fps, 4),
            me=rally["me"],
            quality=rally["quality"],
            ball=ball_track(rally, np.array(frames) / fps),
            events=[{k: n[k] for k in ("kind", "side", "time", "at")} for n in rally["nodes"]],
            flights=rally["checks"],
            camera={k: describe_camera(camera, size)[k] for k in ("position", "forward", "fov")},
        )
    _write(
        folder / "plan.json",
        dict(
            video=video,
            fps=fps,
            width=int(size[0]),
            height=int(size[1]),
            camera=describe_camera(camera, size),
            hand=job["hand"],
            rallies=shown,
        ),
    )
    rallies = [
        {k: r.get(k) for k in ("rally", "quality", "reason")}
        | dict(time=data["rallies"][r["rally"]]["serve"])
        for r in made
    ]
    _write(folder / "index.json", dict(signature=job["signature"], rallies=rallies))
    fill(folder, data)
    twist(folder, data)


if __name__ == "__main__":
    prepare(json.loads(Path(sys.argv[1]).read_text()), lambda s: print(f"{s:.3f}", flush=True))
