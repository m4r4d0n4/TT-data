"""Find where a given player appears in a (long) video.

Approach
--------
1. The user marks the player (bounding box) in one or more frames of the proxy, ideally
   once per side of the table, since the appearance changes a lot (near player is seen
   whole and big, far player is small and partly hidden by the table).
2. Compare colour and brightness in five regions, from head to footwear.
   User-labelled teammates compete with the target anywhere in the frame.
3. Person candidates come from a YOLO person detector when ``ultralytics`` is available
   (GPU), otherwise from a sliding window over the frame.
4. Every sampled frame gets a score = best similarity between any candidate and any
   reference; scores are smoothed and thresholded with hysteresis into intervals.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tt_data import device

logger = logging.getLogger(__name__)

Progress = Callable[[float, str], None]
BoxPx = tuple[int, int, int, int]

# Vertical limits and horizontal inset. Keep the centre for the head and torso.
STRIPES = (
    (0, 0.17, 0.31),
    (0.17, 0.41, 0.18),
    (0.41, 0.60, 0.18),
    (0.60, 0.82, 0.16),
    (0.82, 1, 0.05),
)
STRIPE_WEIGHTS = np.array([0.23, 0.23, 0.19, 0.18, 0.17], dtype=np.float32)
HUE_SECTORS = 8  # chromatic bins
N_COLOURS = 4 + HUE_SECTORS  # black, white, grey, skin + hue sectors
HYSTERESIS_BAND = 0.05


def colour_names(hsv: np.ndarray) -> np.ndarray:
    """Map each HSV pixel (OpenCV ranges) to a colour category index."""
    h = hsv[..., 0].astype(np.int32)
    s = hsv[..., 1].astype(np.int32)
    v = hsv[..., 2].astype(np.int32)
    out = 4 + (h * HUE_SECTORS // 180)
    low_sat = s < 50
    out = np.where(low_sat & (v >= 170), 1, out)  # white
    out = np.where(low_sat & (v < 170), 2, out)  # grey
    skin = (h <= 20) & (s >= 50) & (s <= 170) & (v >= 90)
    out = np.where(skin, 3, out)
    out = np.where(v < 60, 0, out)  # black wins over everything
    return out.astype(np.uint8)


@dataclass(frozen=True)
class Signature:
    """Per-region histograms of colour and brightness."""

    stripes: np.ndarray

    def to_list(self) -> list[list[float]]:
        return self.stripes.round(5).tolist()

    @classmethod
    def from_list(cls, values: Sequence[Sequence[float]]) -> Signature:
        return cls(np.asarray(values, dtype=np.float32))


def signature_from_box(frame_bgr: np.ndarray, box: BoxPx) -> Signature | None:
    names = colour_names(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV))
    return _signature_from_names(names, box, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))


def _signature_from_names(names: np.ndarray, box: BoxPx, gray: np.ndarray) -> Signature | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 12:
        return None
    rows = []
    for a, b, inset in STRIPES:
        region = np.s_[int(y1 + a * h) : int(y1 + b * h), int(x1 + inset * w) : int(x2 - inset * w)]
        crop = names[region]
        if crop.size == 0:
            return None
        counts = np.bincount(crop.ravel(), minlength=N_COLOURS).astype(np.float32)
        light = np.bincount((gray[region] // 32).ravel(), minlength=8).astype(np.float32)
        rows.append(np.concatenate((0.65 * counts, 0.35 * light)) / crop.size)
    return Signature(np.stack(rows))


def similarity(a: Signature, b: Signature) -> float:
    """Weighted Bhattacharyya coefficient over stripes, in ``[0, 1]``."""
    bc = np.sqrt(a.stripes * b.stripes).sum(axis=1)
    return float(np.clip((bc * STRIPE_WEIGHTS).sum() / STRIPE_WEIGHTS.sum(), 0.0, 1.0))


# --- Person candidates -------------------------------------------------------------------


class PersonDetector:
    """YOLO person detector (lazy, shared). ``available`` is False without ultralytics."""

    _lock = threading.Lock()
    _predict_lock = threading.Lock()  # one model shared by API requests and scan jobs
    _model = None
    _failed = False

    def __init__(self, weights: Path, conf: float = 0.25) -> None:
        self.weights = weights
        self.conf = conf

    @property
    def available(self) -> bool:
        return self._load() is not None

    def _load(self):  # noqa: ANN202
        cls = type(self)
        with cls._lock:
            if cls._model is None and not cls._failed:
                try:
                    from ultralytics import YOLO

                    self.weights.parent.mkdir(parents=True, exist_ok=True)
                    cls._model = YOLO(str(self.weights))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Detector YOLO no disponible (%s); uso ventana deslizante", exc)
                    cls._failed = True
            return cls._model

    def detect_scored(self, frame_bgr: np.ndarray) -> list[tuple[BoxPx, float]]:
        model = self._load()
        if model is None:
            return []
        dev = device.torch_device()
        with type(self)._predict_lock:
            result = model.predict(
                frame_bgr, classes=[0], conf=self.conf, verbose=False, device=dev
            )[0]
        return [
            ((int(b[0]), int(b[1]), int(b[2]), int(b[3])), float(c))
            for b, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True)
        ]

    def detect(self, frame_bgr: np.ndarray) -> list[BoxPx]:
        return [box for box, _ in self.detect_scored(frame_bgr)]


def sliding_windows(
    frame_shape: tuple[int, ...], ref_sizes: Iterable[tuple[int, int]], stride_frac: float = 0.25
) -> list[BoxPx]:
    """Candidate boxes with the reference sizes (and 0.75x/1.3x) tiled over the frame."""
    fh, fw = frame_shape[:2]
    boxes: list[BoxPx] = []
    for rw, rh in ref_sizes:
        for scale in (0.75, 1.0, 1.3):
            w, h = max(8, int(rw * scale)), max(16, int(rh * scale))
            if w >= fw or h >= fh:
                continue
            sx, sy = max(2, int(w * stride_frac)), max(2, int(h * stride_frac * 0.5))
            for y in range(0, fh - h + 1, sy):
                for x in range(0, fw - w + 1, sx):
                    boxes.append((x, y, x + w, y + h))
    return boxes


# --- Scanning ---------------------------------------------------------------------------


@dataclass
class Reference:
    signature: Signature
    size_px: tuple[int, int]  # (w, h) at proxy resolution


@dataclass
class Negative:
    """Someone else seen in a reference frame (umpire, opponent...) and where they were."""

    signature: Signature
    center: tuple[float, float] | None  # None for explicitly excluded teammates


NEGATIVE_RADIUS = 0.12  # normalised distance at which a negative's influence is ~60 %


@dataclass
class PlayerModel:
    """Positive references of the player + negatives (other people seen next to them)."""

    positives: list[Reference]
    negatives: list[Negative]

    def score(self, sig: Signature, center: tuple[float, float] | None = None) -> float:
        """Similarity to the player, discounted when someone else explains it better.

        Without negatives it is the plain similarity ``p``. With negatives the margin
        ``p - n`` is mapped to ``[0, 1]`` (``0.5`` = as close to the player as to someone
        else) and multiplied by ``p``. Each negative's similarity is weighted by how close
        the candidate is to where that person was seen: with a fixed camera an umpire in
        black sits in the same place all match, so a black-shirted player elsewhere in the
        frame is not penalised for looking like them.
        """
        p = max(similarity(sig, r.signature) for r in self.positives)
        if not self.negatives:
            return p
        n = 0.0
        limit = 1.0
        for neg in self.negatives:
            if neg.center is None:
                # A tied appearance is ambiguous. Require a positive margin.
                margin = p - similarity(sig, neg.signature)
                limit = min(limit, float(np.clip(0.4 + 8 * margin, 0, 1)))
                continue
            weight = 1.0
            if center is not None:
                d2 = (center[0] - neg.center[0]) ** 2 + (center[1] - neg.center[1]) ** 2
                weight = float(np.exp(-d2 / (2 * NEGATIVE_RADIUS**2)))
            n = max(n, similarity(sig, neg.signature) * weight)
        return min(limit, float(np.clip(0.5 + 2.0 * (p - n), 0.0, 1.0))) * p


def _center(box: BoxPx, shape: tuple[int, ...]) -> tuple[float, float]:
    h, w = shape[:2]
    return ((box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h)


def _iou(a: BoxPx, b: BoxPx) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def build_model(
    marks: Sequence[tuple[np.ndarray, BoxPx]],
    detector: PersonDetector | None,
    excluded: Sequence[tuple[np.ndarray, BoxPx]] = (),
) -> PlayerModel:
    """Positives from the user's boxes; negatives from other detected people in those frames."""
    positives: list[Reference] = []
    negatives: list[Negative] = []
    for frame, box in marks:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        names = colour_names(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
        sig = _signature_from_names(names, box, gray)
        if sig is None:
            raise ValueError("La caja del jugador es demasiado pequeña")
        positives.append(Reference(sig, (box[2] - box[0], box[3] - box[1])))
        if detector is not None and detector.available:
            for other in detector.detect(frame):
                if _iou(other, box) < 0.3:
                    neg = _signature_from_names(names, other, gray)
                    if neg is not None:
                        negatives.append(Negative(neg, _center(other, frame.shape)))
    for frame, box in excluded:
        sig = signature_from_box(frame, box)
        if sig is None:
            raise ValueError("La caja del compañero es demasiado pequeña")
        negatives.append(Negative(sig, None))
    return PlayerModel(positives=positives, negatives=negatives)


@dataclass
class FrameScore:
    time_sec: float
    score: float
    box: BoxPx | None


def score_frame(
    frame_bgr: np.ndarray, model: PlayerModel, detector: PersonDetector | None
) -> tuple[float, BoxPx | None]:
    names = colour_names(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV))
    if detector is not None and detector.available:
        boxes = detector.detect(frame_bgr)
    else:
        boxes = sliding_windows(frame_bgr.shape, [r.size_px for r in model.positives])
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    best, best_box = 0.0, None

    def consider(box: BoxPx) -> None:
        nonlocal best, best_box
        sig = _signature_from_names(names, box, gray)
        if sig is None:
            return
        s = model.score(sig, _center(box, frame_bgr.shape))
        if s > best:
            best, best_box = s, box

    for box in boxes:
        consider(box)
    # Refine the coarse grid so narrow head and shoe regions line up.
    if best_box and not (detector and detector.available):
        x, y, x2, y2 = best_box
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                a, b = round(dx * (x2 - x) / 16), round(dy * (y2 - y) / 16)
                if (
                    x + a >= 0
                    and y + b >= 0
                    and x2 + a <= gray.shape[1]
                    and y2 + b <= gray.shape[0]
                ):
                    consider((x + a, y + b, x2 + a, y2 + b))
    return best, best_box


def scan_video(
    samples: Iterable[tuple[float, np.ndarray]],
    model: PlayerModel,
    detector: PersonDetector | None,
    duration_sec: float,
    progress: Progress | None = None,
) -> list[FrameScore]:
    if not model.positives:
        raise ValueError("Hace falta al menos una referencia del jugador")
    out: list[FrameScore] = []
    for t, frame in samples:
        score, box = score_frame(frame, model, detector)
        out.append(FrameScore(time_sec=t, score=score, box=box))
        if progress and duration_sec > 0 and len(out) % 10 == 0:
            progress(
                min(0.99, t / duration_sec),
                f"Escaneando {t / 60:.0f}/{duration_sec / 60:.0f} min",
            )
    return out


# --- Interval building ------------------------------------------------------------------


@dataclass
class Interval:
    start_sec: float
    end_sec: float
    avg_score: float
    max_score: float
    sample_count: int
    best_time_sec: float


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Running median (robust to single-frame occlusions / misses)."""
    if window <= 1 or len(values) < 3:
        return values
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    return np.array([np.median(padded[i : i + window]) for i in range(len(values))])


def _strong_neighbourhoods(t, scores, threshold, period):
    """Find sustained peaks above the recording's background resemblance.

    A kit shared by many people raises even the median match score. Use elapsed
    seconds rather than frame counts so missing samples cannot bridge long gaps.
    """
    baseline, peak = np.percentile(scores, [50, 98])
    if peak - baseline < 0.035:
        return None  # No separable populations, e.g. one continuous match.
    cutoff = max(threshold, baseline + (peak - baseline) * 2 / 3)
    hits = t[scores >= cutoff]
    required = max(3, int(np.ceil(20 / period)))
    counts = np.searchsorted(hits, t + 90, side="right") - np.searchsorted(hits, t - 90)
    return counts >= required


def build_intervals(
    times: Sequence[float],
    scores: Sequence[float],
    threshold: float,
    merge_gap_sec: float,
    min_segment_sec: float,
    sample_interval_sec: float,
    duration_sec: float | None = None,
    smooth_window: int = 3,
) -> list[Interval]:
    """Hysteresis thresholding: open above ``threshold``, extend while above ``threshold - 0.05``.

    Runs closer than ``merge_gap_sec`` are merged and the result shorter than
    ``min_segment_sec`` dropped. Each interval is padded by half a sample period.
    """
    if len(times) == 0:
        return []
    t = np.asarray(times, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    s = _smooth(raw, smooth_window)
    high, low = threshold, threshold - HYSTERESIS_BAND
    active = np.zeros(len(s), dtype=bool)
    on = False
    for i, v in enumerate(s):
        on = v >= high or (on and v >= low)
        active[i] = on
    # Backward pass so intervals also extend to the left over "low" samples.
    for i in range(len(s) - 2, -1, -1):
        if active[i + 1] and s[i] >= low:
            active[i] = True

    # Only adapt when the ordinary search saturates a long recording.
    if t[-1] - t[0] >= 1800 and len(t) >= 60 and active.mean() >= 0.85:
        strong = _strong_neighbourhoods(t, raw, threshold, sample_interval_sec)
        if strong is not None:
            active &= strong

    runs: list[list[int]] = []
    for i in np.flatnonzero(active):
        if runs and t[i] - t[runs[-1][-1]] <= merge_gap_sec + 1e-6:
            runs[-1].append(int(i))
        else:
            runs.append([int(i)])

    half = sample_interval_sec / 2
    end_limit = duration_sec if duration_sec else float(t[-1]) + half
    intervals: list[Interval] = []
    for idx in runs:
        start = max(0.0, float(t[idx[0]]) - half)
        end = min(end_limit, float(t[idx[-1]]) + half)
        if end - start < min_segment_sec:
            continue
        seg_scores = raw[idx]
        best = idx[int(np.argmax(seg_scores))]
        intervals.append(
            Interval(
                start_sec=round(start, 2),
                end_sec=round(end, 2),
                avg_score=float(np.clip(seg_scores.mean(), 0, 1)),
                max_score=float(np.clip(seg_scores.max(), 0, 1)),
                sample_count=len(idx),
                best_time_sec=float(t[best]),
            )
        )
    return intervals
