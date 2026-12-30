"""What happened in every rally, with the ball in 3D also when nobody sees it.

``chain`` finds which hits and bounces explain best what was seen and heard, and ``flight`` where
they were. Two stories are kept for each rally, one for each possible loser: once the winner is
known, from the scoreboard or the user, the right one is taken without working it out again.

It runs in a process of its own (``python -m tt_data.pipeline.story job.json``), without the GPU,
and leaves ``story.json`` next to the analysis.
"""

import json
import multiprocessing
import os
import sys
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np

from . import chain, flight, sound, space, strokes
from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM

# Bump when the results change so that the stored stories are made again.
VERSION = 3
SIDES = ("near", "far")
KINDS = {
    chain.S: "hit",
    chain.H: "hit",
    chain.F: "bounce",
    chain.B: "bounce",
    chain.D: "bounce",
    chain.N: "net",
    chain.E: "end",
}
# How much better one story must be to say who won, and how much worse to be believed at all
# even if the scoreboard says so.
CLEAR, ABSURD = 15.0, 60.0
# Doubt, in cm, about where the ball is hit when the wrist is seen.
WRIST = dict(near=(45.0, 60.0, 35.0), far=(45.0, 75.0, 35.0))
# Strokes in which one wrist is clearly closer to the ball, to tell the hand of the racket, and
# share of them from which somebody is left-handed.
STROKES, LEFT = 12, 0.65
EDGE = 0.3  # seconds looked at before and after the rally


def signature(strokes_signature, posts):
    return json.dumps([VERSION, strokes_signature, posts])


def camera_of(path, corners, posts, width, height):
    """Camera from the marks, corrected with what the video shows."""
    camera = space.locate(corners, posts, width, height)
    return space.refine(camera, space.background(path), corners)


def describe_camera(camera):
    return dict(
        rotation=camera.rotation.tolist(),
        translation=camera.translation.tolist(),
        focal=camera.focal,
        centre=camera.centre.tolist(),
        bend=camera.bend,
    )


def camera_from(stored):
    return space.Camera(
        np.array(stored["rotation"]),
        np.array(stored["translation"]),
        stored["focal"],
        np.array(stored["centre"]),
        stored["bend"],
        0.0,
    )


def hand_of_rival(data, path):
    """The hand in which the rival holds the racket: the one closer to the ball in the strokes.

    ``path``: rows of (time, x, y) of the ball. Serves do not count: there the ball is in the
    other hand.
    """
    times = [p["time"] for p in data["poses"]]
    votes = []
    for stroke in data["strokes"]:
        if stroke["mine"] or stroke["kind"] == "serve" or not times or not len(path):
            continue
        time = stroke["time"]
        ball = path[np.abs(path[:, 0] - time).argmin()]
        k = min(bisect_left(times, time), len(times) - 1)
        k = min((max(0, k - 1), k), key=lambda i: abs(times[i] - time))
        if abs(ball[0] - time) > 0.05 or abs(times[k] - time) > 0.07:
            continue
        reach = []
        for joints in data["poses"][k]["people"]:
            points = [joints[i] for i in (*strokes.WRISTS, *strokes.SHOULDERS, *strokes.HIPS)]
            if any(p is None for p in points):
                continue
            points = (np.array(points) - ball[1:]) * (16, 9)
            torso = np.linalg.norm(points[2:4].mean(axis=0) - points[4:].mean(axis=0))
            reach.append(np.linalg.norm(points[:2], axis=1) / max(torso, 1e-6))
        if reach:
            left, right = min(reach, key=min)
            if min(left, right) < 1 and abs(left - right) > 0.3:
                votes.append(left < right)
    return "left" if len(votes) >= STROKES and np.mean(votes) >= LEFT else "right"


class People:
    """Where both players are around a rally."""

    def __init__(self, poses, camera, size, hands):
        """``hands``: the one that holds the racket at each end, ``right`` or ``left``."""
        from .scenes import follow, whereabouts  # that module needs this one

        self.seen, self.wrists = {}, {}
        for side in SIDES:
            self.seen[side], times, spots = [], [], []
            for time, joints in follow(poses, camera, size, side):
                spot = whereabouts(joints, camera, size)
                self.seen[side].append((time, spot))
                wrist = joints[strokes.WRISTS[hands[side] == "right"]]
                if wrist:
                    # As far from the camera as the player.
                    ray = camera.ray(np.array(wrist) * size)
                    depth = (np.array([*spot[:2], 20.0]) - camera.position) @ camera.rotation[2]
                    times.append(time)
                    spots.append(camera.position + ray * depth / (ray @ camera.rotation[2]))
            self.wrists[side] = np.array(times), np.array(spots).reshape(-1, 3)

    def at(self, time, side):
        """Place on the floor and the doubt about it, or None."""
        spots = [spot[:2] for t, spot in self.seen[side] if abs(t - time) < 0.25]
        if not spots:
            return None
        x, y = np.median(spots, axis=0)
        # At the far end the feet are hidden: the distance comes from the size, less precise.
        return float(x), float(y), 40.0 if side == "near" else 60.0

    def wrist(self, time, side):
        """Where the wrist of the racket is, or None if it is not seen by then."""
        times, spots = self.wrists[side]
        near = np.flatnonzero(np.abs(times - time) < 0.13)
        if not len(near):
            return None
        return np.array([np.interp(time, times[near], spots[near, k]) for k in range(3)])

    def reach(self, times, side):
        """Where a hit would be at each moment, with its doubt: see ``chain.find``."""
        end = SIDES[side]
        towards = -flight.REACH if end == "near" else flight.REACH
        home = TABLE_LENGTH_CM + 20 if end == "near" else -20.0
        rows = []
        for time in times:
            stand, wrist = self.at(time, end), self.wrist(time, end)
            if stand and wrist is not None:
                # The racket is further than the wrist, nobody knows to which side.
                rows.append([wrist[0], wrist[1] + towards / 2, wrist[2], *WRIST[end]])
            elif stand:
                x, y, doubt = stand
                rows.append([x, y + towards, 20, 60 + doubt / 2, 50 + doubt / 2, 40])
            else:
                rows.append([TABLE_WIDTH_CM / 2, home, 20, 100, 90, 50])
        return np.array(rows, dtype=float)


def tell(camera, sights, rally, hits, bounces, people, scale=1.0, ear=None):
    """The two stories of a rally, by who loses it: ``{side: dict(cost, events, path)}``."""
    start, end = rally["start"] - EDGE, rally["end"] + EDGE
    sights = sights[(sights[:, 0] > start) & (sights[:, 0] < end)]
    hits = [(t, SIDES.index(side)) for t, side in hits]
    landed = [(t, SIDES.index(side)) for t, side in bounces if start < t < end]
    heard = dict(sounds=ear.peaks, loud=ear.loud) if ear else {}
    found = chain.find(camera, sights, people.reach, start, end, scale, hits, landed, **heard)
    result = {}
    for loser, (cost, events) in zip(SIDES, found or (), strict=False):
        if len(events) < 2 or not np.isfinite(cost):
            continue
        nodes = [node_of(event, people) for event in events]
        if nodes[0].kind == "hit":
            wrist = people.wrist(nodes[0].time, nodes[0].side)
            if wrist is not None:
                nodes[0] = replace(nodes[0], wrist=tuple(wrist.round(1).tolist()))
        path = flight.retell(camera, sights, nodes, scale)
        if path:
            result[loser] = dict(cost=cost, events=events, path=path)
    return result


def node_of(event, people):
    side = "net" if event.kind == chain.N else SIDES[event.side]
    stand = people.at(event.time, side) if KINDS[event.kind] == "hit" else None
    return flight.Node(KINDS[event.kind], event.time, side, not event.seen, stand)


def pack(story, scale):
    """A story as it is stored."""
    path = story["path"]
    first = len(path.nodes) - len(story["events"])  # the throw of the serve is not an event
    letters = [None] * first + [chain.NAMES[e.kind] for e in story["events"]]
    return dict(
        cost=round(story["cost"], 1),
        nodes=[
            dict(asdict(node), event=letter, at=np.round(p, 1).tolist(), time=round(float(t), 3))
            for node, letter, p, t in zip(path.nodes, letters, path.points, path.times, strict=True)
        ],
        pushes=np.round(path.pushes, 2).tolist(),
        checks=path.checks(scale),
        seen=np.round(path.seen, 3).tolist(),
        errors=np.round(path.errors, 1).tolist(),
    )


def unpack(stored):
    """The flight of a stored story."""
    names = ("kind", "time", "side", "guessed")
    nodes = [
        flight.Node(*(n[k] for k in names), tuple(n["stand"]) if n["stand"] else None)
        for n in stored["nodes"]
    ]
    return flight.Flight(
        nodes,
        np.array([n["at"] for n in stored["nodes"]]),
        np.array([n["time"] for n in stored["nodes"]]),
        np.array(stored["pushes"]),
        stored["cost"],
        np.array(stored["errors"]),
        np.array(stored["seen"]),
    )


def pick(stories, winner=None):
    """The story to believe, and who loses in it if that can be told.

    ``winner`` is the end of the table that won, if known by other means.
    """
    if not stories:
        return None, None
    order = sorted(stories, key=lambda side: stories[side]["cost"])
    best = order[0]
    gap = stories[order[1]]["cost"] - stories[best]["cost"] if len(order) > 1 else 0.0
    if winner:
        loser = "far" if winner == "near" else "near"
        if loser == best or loser in stories and gap < ABSURD:
            return stories[loser], loser
        return stories[best], None
    return stories[best], best if gap >= CLEAR else None


_STORY_CACHE_LIMIT = 2
_story_cache: OrderedDict[Path, tuple[tuple[int, int], dict]] = OrderedDict()
_story_lock = Lock()


def _read_story(path, revision):
    with _story_lock:
        hit = _story_cache.get(path)
        if hit and hit[0] == revision:
            _story_cache.move_to_end(path)
            return hit[1]
    data = json.loads(path.read_text(encoding="utf-8"))
    with _story_lock:
        _story_cache[path] = (revision, data)
        _story_cache.move_to_end(path)
        while len(_story_cache) > _STORY_CACHE_LIMIT:
            _story_cache.popitem(last=False)
    return data


def read(folder, wanted):
    """Stored stories of a match, or None if missing or made from something else."""
    path = folder / "story.json"
    try:
        st = path.stat()
        kept = _read_story(path, (st.st_mtime_ns, st.st_size))
    except (OSError, ValueError):
        return None
    return kept if kept.get("signature") == wanted else None


_WORKER_CTX: tuple | None = None


_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _default_workers() -> int:
    """CPU worker count for parallel rally solving, bounded to keep RAM footprint small."""
    raw = os.environ.get("TT_STORY_WORKERS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return min(4, max(1, (os.cpu_count() or 2) // 2))


def _init_worker(camera_desc, scale, size_xy, ear_data) -> None:
    global _WORKER_CTX
    camera = camera_from(camera_desc)
    size = np.asarray(size_xy, dtype=float)
    ear = SimpleNamespace(peaks=ear_data[0], loud=ear_data[1]) if ear_data else None
    _WORKER_CTX = (camera, scale, size, ear)


def _tell_rally(task, ctx=None):
    camera, scale, size, ear = ctx or _WORKER_CTX
    index, rally, hits, sights_slice, bounces_slice, poses_slice, hands = task
    people = People(poses_slice, camera, size, hands)
    found = tell(camera, sights_slice, rally, hits, bounces_slice, people, scale, ear)
    return index, {side: pack(story, scale) for side, story in found.items()}


def prepare(job, progress=lambda share: None, workers=None):
    """Tell every rally of a match, using CPU worker processes when helpful."""
    folder, video = Path(job["match"]), job["video"]
    if read(folder, job["story"]):
        return
    base = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
    data = base | json.loads((folder / "strokes.json").read_text(encoding="utf-8"))
    capture = cv2.VideoCapture(video)
    size = np.array([capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    capture.release()
    corners, _ = strokes.straighten(job["corners"], base["bounces"], data["rallies"])
    camera, scale = camera_of(video, corners, job["posts"], *size.astype(int)), size[0] / 1920
    ear = sound.listen(video, [b["time"] for b in data["bounces"] if not b.get("estimated")])
    path = strokes.path_of(data["trail"])
    sights = np.array([(t, x * size[0], y * size[1]) for t, x, y in path]).reshape(-1, 3)
    sights_t = sights[:, 0].tolist() if len(sights) else []
    bounces = sorted(((b["time"], b["zone"]["half"]) for b in data["bounces"]), key=lambda b: b[0])
    bounce_t = [b[0] for b in bounces]
    times = [p["time"] for p in data["poses"]]
    rival = hand_of_rival(data, np.array(path).reshape(-1, 3))
    hits_by_rally: dict[int, list[tuple[float, str]]] = {}
    for stroke in data["strokes"]:
        hits_by_rally.setdefault(stroke["rally"], []).append((stroke["time"], stroke["side"]))

    rallies = data["rallies"]
    tasks = []
    for index, rally in enumerate(rallies):
        start, end = rally["start"] - EDGE, rally["end"] + EDGE
        s_lo, s_hi = bisect_left(sights_t, start), bisect_right(sights_t, end)
        b_lo, b_hi = bisect_left(bounce_t, start), bisect_right(bounce_t, end)
        p_lo = bisect_left(times, rally["start"] - 1)
        p_hi = bisect_left(times, rally["end"] + 1)
        mine = data["sides"][index]
        hands = {side: job["hand"] if side == mine else rival for side in SIDES}
        tasks.append(
            (
                index,
                rally,
                hits_by_rally.get(index, []),
                sights[s_lo:s_hi],
                bounces[b_lo:b_hi],
                data["poses"][p_lo:p_hi],
                hands,
            )
        )

    total = len(tasks)
    told: list[dict] = [{} for _ in range(total)]
    n_workers = max(1, _default_workers() if workers is None else int(workers))
    camera_desc = describe_camera(camera)
    if n_workers <= 1 or total <= 1:
        ctx = (camera, scale, size, ear)
        for done, task in enumerate(tasks, 1):
            idx, packed = _tell_rally(task, ctx=ctx)
            told[idx] = packed
            progress(done / total)
    else:
        ear_data = (ear.peaks, ear.loud) if ear is not None else None
        mp_ctx = multiprocessing.get_context("spawn")
        # Submit longest rallies first (LPT) so slow points never sit at the tail of the pool.
        ordered = sorted(tasks, key=lambda t: t[1]["end"] - t[1]["start"], reverse=True)
        prev_env = {k: os.environ.get(k) for k in _BLAS_VARS}
        for var in _BLAS_VARS:
            os.environ[var] = "1"
        try:
            pool = ProcessPoolExecutor(
                max_workers=min(n_workers, total),
                mp_context=mp_ctx,
                initializer=_init_worker,
                initargs=(camera_desc, scale, size.tolist(), ear_data),
            )
            futures = [pool.submit(_tell_rally, task) for task in ordered]
            try:
                for done, fut in enumerate(as_completed(futures), 1):
                    idx, packed = fut.result()
                    told[idx] = packed
                    progress(done / total)
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
        finally:
            for var, old in prev_env.items():
                if old is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = old

    result = dict(
        signature=job["story"], camera=camera_desc, heard=ear is not None, rallies=told
    )
    draft = folder / "story.tmp"
    draft.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    draft.replace(folder / "story.json")
    with _story_lock:
        _story_cache.pop(folder / "story.json", None)


if __name__ == "__main__":
    for var in _BLAS_VARS:
        os.environ.setdefault(var, "1")
    prepare(json.loads(Path(sys.argv[1]).read_text()), lambda s: print(f"{s:.3f}", flush=True))
