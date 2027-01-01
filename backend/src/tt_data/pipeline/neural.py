"""WASB ball detector (Uplifting Table Tennis weights) and bounces from its trajectory."""

from contextlib import contextmanager, suppress
from functools import lru_cache
from math import hypot
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import cv2
import numpy as np

from tt_data import device

from .calibration import TableCalibration, zone_of
from .occlusion import recover

# Network input. A 960x576 crop of a 1080p frame keeps the scale used in training.
SIZE = (640, 384)
CROP = (960, 576)
BATCH = 16
PREFETCH = 8
MIN_CONFIDENCE = 0.5
# Between points the ball is held or out of sight. One frame in PROBE is checked first and
# only the REACH frames around a ball that travels MOVED pixels are analysed in full.
PROBE = 8
REACH = 24
PROBE_CONFIDENCE = 0.3
MOVED = 60
_lock = Lock()


class Unavailable(RuntimeError):
    """No weights, no torch or no GPU: callers fall back to the classic detector."""


@lru_cache(maxsize=1)
def _load(weights, dev):
    import torch
    from torch.export.passes import move_to_device_pass

    program = move_to_device_pass(torch.export.load(weights), dev)
    module = program.module()
    if dev == "cuda":
        # Half precision and channels-last run 25 % faster than autocast on an RTX 3060.
        return module.half().to(memory_format=torch.channels_last)
    return module


def detect(triples, weights):
    """Return (x, y, confidence) in network pixels for each (previous, current, next) RGB crop."""
    try:
        import torch

        dev = device.torch_device()
        if not weights.is_file() or dev == "cpu":
            raise Unavailable("Faltan los pesos o la GPU")
        batch = np.stack([np.concatenate(t, axis=2) for t in triples])
        with _lock, torch.inference_mode():
            x = torch.from_numpy(batch).to(dev).permute(0, 3, 1, 2).float() / 255
            mean = x.new_tensor([0.485, 0.456, 0.406] * 3).view(1, 9, 1, 1)
            std = x.new_tensor([0.229, 0.224, 0.225] * 3).view(1, 9, 1, 1)
            x = (x - mean) / std
            if dev == "cuda":
                x = x.half().to(memory_format=torch.channels_last)
            heat = _load(weights, dev)(x)[:, 0].float().cpu().numpy()
            del x
            device.empty_cache()
    except (ImportError, OSError, RuntimeError) as exc:
        raise Unavailable(str(exc)) from exc
    return [peak(h) for h in heat]


def peak(heat):
    """Heatmap maximum, refined with the centroid of its neighbourhood."""
    y, x = np.unravel_index(int(heat.argmax()), heat.shape)
    top, left = max(0, y - 2), max(0, x - 2)
    patch = np.clip(heat[top : y + 3, left : x + 3], 0, None)
    total = patch.sum()
    if total <= 0:
        return float(x), float(y), 0.0
    rows, cols = np.mgrid[top : top + patch.shape[0], left : left + patch.shape[1]]
    return (
        float((cols * patch).sum() / total),
        float((rows * patch).sum() / total),
        float(heat[y, x]),
    )


def crop_box(corners, w, h):
    """Window with the network's aspect ratio around the table, with room above for the flight."""
    points = np.array(corners) * [w, h]
    (left, top), (right, bottom) = points.min(axis=0), points.max(axis=0)
    scale = w / 1920
    width = max(CROP[0] * scale, right - left + 320 * scale)
    width = max(width, (bottom - top + 320 * scale) * SIZE[0] / SIZE[1])
    width = min(width, w, h * SIZE[0] / SIZE[1])
    height = width * SIZE[1] / SIZE[0]
    x = np.clip((left + right - width) / 2, 0, w - width)
    y = np.clip(bottom + 110 * scale - height, 0, h - height)
    return int(x), int(y), int(width), int(height)


def runs(points, scale):
    """Split detections into continuous flights, dropping isolated ones."""
    current = []
    for i, p in enumerate(points):
        if p is None:
            continue
        if current:
            j = current[-1]
            q = points[j]
            if i - j > 2 or hypot(p[0] - q[0], p[1] - q[1]) > 130 * scale * (i - j):
                if len(current) >= 4:
                    yield current
                current = []
        current.append(i)
    if len(current) >= 4:
        yield current


def bounces(points, run, scale):
    """Find upward impulses that keep the horizontal direction (a racket reverses it).

    In free flight the image y accelerates downwards, so a clear drop in vertical
    speed can only come from the table or from a racket.
    """
    found = []
    for k in range(2, len(run) - 2):
        before, after = run[k - 2 : k + 1], run[k + 1 : k + 3]
        # The contact lies between the k-th and the (k+1)-th observation.
        a, b, c = (np.array(points[i][:2]) for i in before)
        d, e = (np.array(points[i][:2]) for i in after)
        incoming = (c - a) / (before[2] - before[0])
        outgoing = (e - d) / (after[1] - after[0])
        impulse = incoming[1] - outgoing[1]
        if incoming[1] < 1.5 * scale or impulse < 6 * scale:
            continue
        if incoming[0] * outgoing[0] <= 0 or not 0.4 < outgoing[0] / incoming[0] < 2.2:
            continue
        gap = after[0] - before[2]
        # Both flight lines meet at the contact height.
        hit = (d[1] - c[1] - gap * outgoing[1]) / impulse
        if not -0.6 <= hit <= gap + 0.6:
            continue
        hit = float(np.clip(hit, 0, gap))
        x = c[0] + (d[0] - c[0]) * hit / gap
        y = max(c[1] + incoming[1] * hit, c[1], d[1])
        found.append((float(impulse), before[2] + hit, x, y, (c, d)))
    # The same contact shows up in neighbouring windows: keep the strongest impulse.
    kept = []
    for item in sorted(found, key=lambda f: -f[0]):
        if all(abs(item[1] - other[1]) > 3 for other in kept):
            kept.append(item)
    return sorted(kept, key=lambda f: f[1])


@contextmanager
def _video_frames(path, start, end, prefetch=PREFETCH):
    """Open, decode and release ``VideoCapture`` on one worker thread to overlap CPU and GPU."""
    sentinel = object()
    buf: Queue = Queue(maxsize=prefetch)
    stop = Event()
    meta: dict[str, int] = {}
    ready = Event()
    err: list[BaseException] = []

    def reader() -> None:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                err.append(ValueError("No se pudo abrir el vídeo"))
                ready.set()
                return
            meta["w"], meta["h"] = int(cap.get(3)), int(cap.get(4))
            cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
            ready.set()
            while not stop.is_set():
                ok, image = cap.read()
                time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not ok or time > end:
                    break
                item = (time, image)
                while not stop.is_set():
                    try:
                        buf.put(item, timeout=0.1)
                        break
                    except Full:
                        continue
        except BaseException as exc:  # noqa: BLE001
            err.append(exc)
            ready.set()
        finally:
            cap.release()
            while True:
                try:
                    buf.put(sentinel, timeout=0.1)
                    break
                except Full:
                    if stop.is_set():
                        with suppress(Empty):
                            buf.get_nowait()

    thread = Thread(target=reader, daemon=True)
    thread.start()
    ready.wait()
    if err:
        thread.join()
        raise err[0]

    def stream():
        while True:
            item = buf.get()
            if item is sentinel:
                break
            yield item
        if err:
            raise err[0]

    try:
        yield meta["w"], meta["h"], stream()
    finally:
        stop.set()
        while True:
            try:
                buf.get_nowait()
            except Empty:
                break
        thread.join()


def scan(path, corners, start, end, weights, sample=None, trail=None):
    """Same contract as ball.scan, using the neural detector."""
    if not weights or not weights.is_file():
        raise Unavailable("Faltan los pesos de WASB")
    with _video_frames(path, start, end) as (w, h, frames):
        cal = TableCalibration.from_corners(corners, w, h)
        left, top, width, height = crop_box(corners, w, h)
        zoom = width / SIZE[0]
        scale = w / 1920
        times, crops, points = [], [], []

        seen = {}
        queue = []
        probed = decided = released = 0

        def run(indices):
            triples = [(crops[max(0, i - 1)], crops[i], crops[i + 1]) for i in indices]
            for i, (x, y, confidence) in zip(indices, detect(triples, weights), strict=True):
                seen[i] = (x * zoom, y * zoom) if confidence >= PROBE_CONFIDENCE else None
                if confidence >= MIN_CONFIDENCE:
                    points[i] = (left + (x + 0.5) * zoom - 0.5, top + (y + 0.5) * zoom - 0.5)

        def moving(k):
            """The ball travelled between this probe and one of its neighbours."""
            here = seen.get(k)
            return here and any(
                there and hypot(there[0] - here[0], there[1] - here[1]) > MOVED * scale
                for there in (seen.get(k + step * PROBE) for step in (-2, -1, 1, 2))
            )

        def flush(last=False):
            nonlocal probed, decided, released
            batch_limit = device.batch_size(BATCH)
            points.extend([None] * (len(crops) - len(points)))
            usable = len(crops) - 1  # the last frame has no successor yet
            while True:
                probes = list(range(probed, usable, PROBE))[:batch_limit]
                if not probes or (len(probes) < batch_limit and not last):
                    break
                run(probes)
                probed = probes[-1] + PROBE
            # A frame is decided once every probe within reach has been seen.
            limit = usable if last else min(usable, probed - 3 * PROBE - REACH)
            for i in range(decided, limit):
                first = -(-max(0, i - REACH) // PROBE) * PROBE
                near = range(first, min(usable, i + REACH + 1), PROBE)
                if i not in seen and any(moving(k) for k in near):
                    queue.append(i)
            decided = max(decided, limit)
            while queue and (last or len(queue) >= batch_limit):
                run(queue[:batch_limit])
                del queue[:batch_limit]
            keep = min([decided, probed, *queue[:1]]) - 1
            for i in range(released, keep):
                crops[i] = None
            released = max(released, keep)

        for time, image in frames:
            if sample:
                sample(time, image)
            crop = image[top : top + height, left : left + width]
            crop = cv2.cvtColor(cv2.resize(crop, SIZE), cv2.COLOR_BGR2RGB)
            if crops and np.abs(crops[-1].astype(np.int16) - crop).mean() < 0.35:
                # Repeated frames carry no motion. Keep the instant of the last copy.
                times[-1] = time
                continue
            times.append(time)
            crops.append(crop)
            flush()
        flush(last=True)

    def normal(track):
        return [(float(x / w), float(y / h)) for x, y in track]

    events = []
    samples = [(t, []) for t in times[: len(points)]]
    for run in runs(points, scale):
        for i in run:
            samples[i][1].append((*points[i], 6 * scale))
        if trail is not None:
            for a, b, c in zip(run, run[1:], run[2:], strict=False):
                trail.append(dict(time=times[b], track=normal(points[i] for i in (a, b, c))))
        for _, at, x, y, (c, d) in bounces(points, run, scale):
            px, py = cal.image_to_cm([(x / w, (y + 5 * scale) / h)])[0]
            zone = zone_of(px, py)
            if zone:
                events.append(
                    dict(
                        time=float(np.interp(at, range(len(times)), times)),
                        x=float(px),
                        y=float(py),
                        zone=zone,
                        track=normal([c, (x, y), d]),
                    )
                )
    for i, j, line, impact in recover(samples, scale):
        begin, finish = samples[i][0], samples[j][0]
        track = normal(line)
        if impact:
            hit, x, y = impact
            at = begin + (finish - begin) * hit / (j - i)
            if any(abs(e["time"] - at) < 0.14 for e in events):
                continue
            px, py = cal.image_to_cm([(x / w, y / h)])[0]
            zone = zone_of(px, py)
            if zone is None:
                continue
            events.append(
                dict(time=at, x=float(px), y=float(py), zone=zone, track=track, estimated=True)
            )
        if trail is not None:
            trail.append(dict(time=begin, track=track, estimated=True))
    return sorted(events, key=lambda e: e["time"])
