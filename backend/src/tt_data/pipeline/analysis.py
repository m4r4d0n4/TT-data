"""Whole-match analysis: computed once, stored next to the video and only read on playback."""

import json
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from math import hypot
from pathlib import Path
from threading import Lock

import cv2

from . import cut, playback, pose, report, scoreboard, strokes

# Bump when the results change so stored analyses are computed again.
VERSION = 1
# The same for the scoreboard, which is read again on its own, on the CPU.
SCORES_VERSION = 2
# The same for strokes, which are worked out from the stored analysis without the GPU.
STROKES_VERSION = 5
# The same for the poses, which can be repeated without following the ball again.
POSES_VERSION = 2
# The same for where each rally starts and ends, worked out without the GPU.
RALLIES_VERSION = 5
POSE_EVERY = 0.09
IDLE_POSE_EVERY = 1.0
ACTIVE_POSE_PAD = 3.0
BLOCK = 5
SAME_STROKE = 0.15


class Cancelled(RuntimeError):
    """The match was deleted or recalibrated while it was being analysed."""


def signature(path, config):
    """Identify what an analysis depends on: the video, the marks and the algorithm."""
    stat = path.stat()
    return json.dumps([VERSION, stat.st_size, stat.st_mtime_ns, config])


def rallies(bounces, trail):
    """Group bounces into rallies. The first bounce that travels is taken as the serve."""
    groups = []
    for b in sorted(bounces, key=lambda b: b["time"]):
        if groups and b["time"] - groups[-1][-1]["time"] < 2:
            groups[-1].append(b)
        else:
            groups.append([b])
    flights = []
    for t in sorted(p["time"] for p in trail):
        if flights and t - flights[-1][1] < 0.4:
            flights[-1][1] = t
        else:
            flights.append([t, t])
    found = []
    for group in groups:
        # Dribbling the ball before serving repeats the same spot of the table.
        while (
            len(group) > 1
            and hypot(group[1]["x"] - group[0]["x"], group[1]["y"] - group[0]["y"]) < 50
        ):
            group = group[1:]
        if len(group) < 2:
            continue
        serve, last = group[0]["time"], group[-1]["time"]
        start = next((a for a, b in flights if a <= serve <= b), serve)
        end = next((b for a, b in flights if a <= last <= b), last)
        start = max(0, min(serve - 1, max(start - 0.4, serve - 2.5)))
        end = max(last + 1, min(end + 0.4, last + 2.5))
        if found and start <= found[-1]["end"]:
            start = found[-1]["end"]
        found.append(
            dict(start=round(start, 2), serve=round(serve, 2), end=round(end, 2), hits=len(group))
        )
    return found


def read_scores(path, board):
    """Score changes and the warnings to show."""
    try:
        return scoreboard.scan(path, board) if board else [], []
    except (ValueError, TypeError):
        return [], ["Marcador"]


def active_windows(bounces, trail=(), pad=ACTIVE_POSE_PAD):
    """Merged [start, end] intervals around active play (bounces, or trail if no bounces)."""
    source = bounces if bounces else trail
    spans = []
    for item in source:
        if isinstance(item, dict) and "time" in item:
            t = item["time"]
            spans.append((max(0.0, t - pad), t + pad))
    if not spans:
        return []
    spans.sort()
    merged = [spans[0]]
    for a, b in spans[1:]:
        prev_a, prev_b = merged[-1]
        if a <= prev_b:
            merged[-1] = (prev_a, max(prev_b, b))
        else:
            merged.append((a, b))
    return merged


def _next_pose_time(time, windows, win_idx):
    """Dense sampling inside active ball windows, sparse during dead time."""
    if windows is None:
        return time + POSE_EVERY, 0
    n = len(windows)
    while win_idx < n and windows[win_idx][1] < time:
        win_idx += 1
    if win_idx < n and windows[win_idx][0] <= time <= windows[win_idx][1]:
        return time + POSE_EVERY, win_idx
    nxt = time + IDLE_POSE_EVERY
    if win_idx < n and windows[win_idx][0] < nxt:
        nxt = windows[win_idx][0]
    return nxt, win_idx


def _pack_people(people):
    return [[j and [round(j[0], 4), round(j[1], 4)] for j in p["joints"]] for p in people]


def scan_poses(path, weights, right, duration, progress, windows=None):
    """Extract poses in GPU batches; dense inside ``windows`` and sparse between points."""
    skeletons, warnings = [], []
    network = pose.choose()
    batch_size = max(1, pose.BATCH)
    batch_times, batch_images = [], []
    told = due = 0.0
    win_idx = 0

    def flush():
        nonlocal told
        if not batch_images or "Postura" in warnings:
            batch_times.clear()
            batch_images.clear()
            return
        try:
            batch_people = pose.estimate_batch(batch_images, weights, right, network)
        except (ImportError, OSError, RuntimeError):
            warnings.append("Postura")
            batch_times.clear()
            batch_images.clear()
            return
        for t, people in zip(batch_times, batch_people, strict=True):
            skeletons.append(dict(time=round(t, 3), people=_pack_people(people)))
        last_t = batch_times[-1]
        if last_t >= told:
            told = last_t + 2
            progress(min(0.98, last_t / max(duration, 1)))
        batch_times.clear()
        batch_images.clear()

    capture = cv2.VideoCapture(str(path))
    try:
        while capture.grab():
            if "Postura" in warnings:
                break
            time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if time < due:
                continue
            ok, image = capture.retrieve()
            if not ok:
                continue
            due, win_idx = _next_pose_time(time, windows, win_idx)
            batch_times.append(time)
            batch_images.append(image)
            if len(batch_images) >= batch_size:
                flush()
        flush()
    finally:
        capture.release()
    return skeletons, warnings


def pose_again(path, weights, config, duration, progress, windows=None):
    """Only the poses, as skeletons and warnings."""
    return scan_poses(path, weights, config[2], duration, progress, windows=windows)


def compute(path, weights, config, duration, progress):
    table, board, right = config
    trail, warnings = [], []
    told_ball = 0.0

    def on_ball_time(time):
        nonlocal told_ball
        if time >= told_ball:
            told_ball = time + 2
            progress(min(0.45, 0.45 * time / max(duration, 1)))

    with ThreadPoolExecutor(max_workers=1) as reader:
        # The scoreboard is read on the CPU while the GPU follows the ball and then poses.
        reading = reader.submit(read_scores, path, board)
        bounces, learned = playback.track_ball(
            path,
            table,
            0,
            duration + 1,
            weights / "utt-wasb.pt2",
            None,
            trail,
            on_time=on_ball_time,
        )
        windows = active_windows(bounces, trail) if learned else None
        skeletons, pose_warnings = scan_poses(
            path,
            weights,
            right,
            duration,
            lambda frac: progress(0.45 + 0.53 * frac),
            windows=windows,
        )
        warnings += pose_warnings
        if not learned:
            trail = playback.filter_events(trail, skeletons)
            bounces = playback.filter_events(bounces, skeletons)
        scores, unread = reading.result()
        warnings += unread
    trail.sort(key=lambda p: p["time"])
    found = dict(poses=skeletons, trail=trail, bounces=bounces, scores=scores, warnings=warnings)
    return found | recut(found, table)


def recut(data, corners):
    """Rallies of an analysis, with the help of the scoreboard, and which are not points."""
    bounces, trail = data.get("bounces"), data["trail"]
    if not bounces:
        return dict(rallies=[], doubts=[])
    simple = rallies(bounces, trail)
    found = cut.rallies(bounces, trail, data["scores"], corners, simple, data.get("poses", ()))
    return dict(rallies=found, doubts=[i for i, r in enumerate(found) if r.pop("doubt", False)])


def _write(dest, value):
    if not dest.parent.is_dir():
        raise Cancelled("El partido se ha borrado")
    tmp = dest.with_name(uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
        tmp.replace(dest)
        _clear_read_cache()  # two writes may share the same modification time
    finally:
        tmp.unlink(missing_ok=True)


def _strokes_signature(path, config, player):
    references = [(str(video), time, box) for video, time, box in player[0]]
    return json.dumps([STROKES_VERSION, signature(path, config), references, player[1]])


def run(path, dest, weights, config, duration, progress, player=((), "near")):
    """``player``: marks of the user as (video, time, box) and the end where they start."""
    data = _stored(path, dest, config)
    if data is None:
        data = dict(
            signature=signature(path, config),
            scores_version=SCORES_VERSION,
            poses_version=POSES_VERSION,
            rallies_version=RALLIES_VERSION,
        )
        data |= compute(path, weights, config, duration, progress)
        _write(dest, data)
    if not _poses_current(data):
        windows = active_windows(data.get("bounces", ()), data.get("trail", ()))
        skeletons, unseen = pose_again(path, weights, config, duration, progress, windows=windows)
        warnings = [w for w in data["warnings"] if w != "Postura"] + unseen
        data = data | dict(poses_version=POSES_VERSION, warnings=warnings)
        data["poses"] = skeletons or data.get("poses", [])
        _write(dest, data)
    if not _scores_current(data):
        scores, unread = read_scores(path, config[1])
        warnings = [w for w in data["warnings"] if w != "Marcador"] + unread
        data = data | dict(scores_version=SCORES_VERSION, scores=scores, warnings=warnings)
        data["rallies_version"] = None
    if not _rallies_current(data):
        data = data | dict(rallies_version=RALLIES_VERSION) | recut(data, config[0])
        _write(dest, data)
    progress(0.99)
    hand = "right" if config[2] else "left"
    extra = dict(signature=_strokes_signature(path, config, player))
    extra |= strokes.derive(path, data, config[0], hand, *player)
    _write(dest.with_name("strokes.json"), extra)
    return data | extra


_CACHE_LIMIT = 4
_read_cache: OrderedDict[Path, tuple[tuple[int, int], dict]] = OrderedDict()
_read_lock = Lock()


def _clear_read_cache() -> None:
    with _read_lock:
        _read_cache.clear()


def _read(dest, revision):
    with _read_lock:
        hit = _read_cache.get(dest)
        if hit and hit[0] == revision:
            _read_cache.move_to_end(dest)
            return hit[1]
    data = json.loads(dest.read_text(encoding="utf-8"))
    with _read_lock:
        _read_cache[dest] = (revision, data)
        _read_cache.move_to_end(dest)
        while len(_read_cache) > _CACHE_LIMIT:
            _read_cache.popitem(last=False)
    return data


def _load(dest, wanted):
    try:
        st = dest.stat()
        data = _read(dest, (st.st_mtime_ns, st.st_size))
    except (OSError, ValueError):
        return None
    return data if data.get("signature") == wanted else None


def _stored(path, dest, config):
    return _load(dest, signature(path, config))


def _poses_current(data):
    return data.get("poses_version", 1) == POSES_VERSION


def _scores_current(data):
    return data.get("scores_version", 1) == SCORES_VERSION


def _rallies_current(data):
    return data.get("rallies_version", 1) == RALLIES_VERSION


def load(path, dest, config, player=((), "near")):
    """Stored analysis, or None when missing or made with other marks."""
    data = _stored(path, dest, config)
    if data and not (_scores_current(data) and _poses_current(data) and _rallies_current(data)):
        return None
    extra = data and _load(dest.with_name("strokes.json"), _strokes_signature(path, config, player))
    return data | extra if extra else None


def read_labels(dest):
    try:
        return json.loads(dest.with_name("labels.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []


def save_label(dest, label):
    """Corrections live apart from the analysis so that repeating it never loses them."""
    labels = [v for v in read_labels(dest) if abs(v["time"] - label["time"]) > SAME_STROKE]
    _write(dest.with_name("labels.json"), sorted([*labels, label], key=lambda v: v["time"]))


def delete_label(dest, time):
    """Remove a saved stroke correction near ``time``."""
    labels = read_labels(dest)
    kept = [v for v in labels if abs(v["time"] - time) > SAME_STROKE]
    if len(kept) != len(labels):
        _write(dest.with_name("labels.json"), kept)


def labelled(data, dest):
    """Strokes with their corrections. ``counted`` is false in rallies that are not points."""
    labels = read_labels(dest)
    skipped = report.not_points(data, read_points(dest, "far")["winners"])
    result = []
    for stroke in data["strokes"]:
        near = [v for v in labels if abs(v["time"] - stroke["time"]) <= SAME_STROKE]
        label = min(near, key=lambda v: abs(v["time"] - stroke["time"]), default=None)
        if not stroke.get("seen", True):
            label = None  # the clip showed something else
        result.append(dict(stroke, label=label, counted=stroke.get("rally") not in skipped))
    return result


def read_points(dest, left):
    """What the user says about the result. ``left``: end whose player has the left number."""
    try:
        return json.loads(dest.with_name("points.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return dict(left=left, confirmed=False, winners=[])


def save_winner(dest, left, time, winner):
    """``winner`` is None to go back to what the scoreboard says."""
    points = read_points(dest, left)
    kept = [w for w in points["winners"] if abs(w["time"] - time) >= report.SAME_RALLY]
    if winner:
        kept.append(dict(time=time, winner=winner))
    _write(dest.with_name("points.json"), points | dict(winners=kept))


def save_left(dest, left):
    _write(dest.with_name("points.json"), read_points(dest, left) | dict(left=left, confirmed=True))


def window(data, start):
    """One block of playback, with the score that was already on display when it starts."""
    end = start + BLOCK

    def within(items, before=0.3):
        return [i for i in items if start - before <= i["time"] < end + 0.1]

    shown = [s for s in data["scores"] if s["time"] <= start][-1:]
    return dict(
        poses=within(data["poses"]),
        trail=within(data["trail"]),
        bounces=within(data["bounces"], 1),
        strokes=within(data["strokes"], 1),
        scores=shown + [s for s in data["scores"] if start < s["time"] < end],
        warnings=data["warnings"],
    )
