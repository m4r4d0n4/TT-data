"""Experimental OCR for the flip cards of a table-tennis scoreboard.

Two kinds of board are known: two adjacent white cards with dark digits (``FrameReader``)
and a dark board with white digits and the games in small print between the points
(``DarkReader``). The first one works as follows.

The calibrated quad is only a hint: each frame we look for the white point cards in a
widened region around it (camera pans, imprecise clicks), rectify them and read the
digits with a nearest-neighbour classifier (gradient histograms) built from real glyphs
of these flip cards.
Event times are absolute times of the match clip, in seconds.
"""

import base64
import zlib
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from .calibration import rectify_quad

ROI_HEIGHT = 120  # working scale: calibrated quad height in pixels
SAMPLE_SEC = 0.24
DARK_HEIGHT = 214  # the same for dark boards, including a margin of half the board
MAX_DISTANCE = 0.08  # nearest-neighbour acceptance threshold (mean abs feature distance)

# Gradient-orientation features (see ``features``) of condensed flip-card digits, one
# record per glyph (label byte + uint8 features), from hand-checked frames of real
# matches. Regenerate with ``features`` if the segmentation changes.
_TEMPLATES = (
    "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"
)
# The same for the white digits of dark boards, once inverted.
_DARK_TEMPLATES = (
    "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"
)
N_FEATURES = 65


def features(patch, aspect):
    """8-bin gradient-orientation histograms on a 2x4 grid of the glyph + its aspect."""
    g = cv2.resize(patch, (16, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    bins = np.minimum((np.arctan2(gy, gx) % np.pi / np.pi * 8).astype(int), 7)
    hist = [
        np.bincount(bins[y : y + 8, x : x + 8].ravel(), mag[y : y + 8, x : x + 8].ravel(), 8)
        for y in range(0, 32, 8)
        for x in range(0, 16, 8)
    ]
    f = np.concatenate(hist)
    f /= np.linalg.norm(f) + 1e-6
    return np.r_[f, [min(aspect, 1.0)]].astype(np.float32)


def _load_templates(lines):
    blob = np.frombuffer(zlib.decompress(base64.b64decode("".join(lines))), np.uint8)
    recs = blob.reshape(-1, N_FEATURES + 1)
    return recs[:, 0].astype(int), recs[:, 1:].astype(np.float32) / 255


LABELS, FEATURES = _load_templates(_TEMPLATES)
DARK = _load_templates(_DARK_TEMPLATES)


def classify(patch, aspect, templates=None):
    """Return (digit, distance) for a grayscale glyph patch (dark digit on white)."""
    labels, known = templates or (LABELS, FEATURES)
    dist = np.abs(known - features(patch, aspect)).mean(axis=1)
    best = int(np.argmin(dist))
    return int(labels[best]), float(dist[best])


def _deskew(gray, mask):
    h, w = mask.shape
    m = cv2.moments(mask[2:-2, 2:-2], True)
    if m["mu02"] < 1e-3:
        return gray, mask
    skew = float(np.clip(m["mu11"] / m["mu02"], -0.45, 0.45))
    shear = np.float32([[1, -skew, skew * h / 2], [0, 1, 0]])
    return (
        cv2.warpAffine(gray, shear, (w, h), borderMode=cv2.BORDER_REPLICATE),
        cv2.warpAffine(mask, shear, (w, h), flags=cv2.INTER_NEAREST),
    )


def glyphs(gray):
    """Digits of a rectified card pair, left to right, as (x0, x1, gray patch, aspect)."""
    h, w = gray.shape
    gray = gray[int(h * 0.03) : h - int(h * 0.03), int(w * 0.02) : w - int(w * 0.02)]
    h, w = gray.shape
    if h < 10 or w < 10 or gray.std() < 12:
        return []
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    gray, mask = _deskew(gray, (gray < thr).astype(np.uint8) * 255)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    parts = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if ch < 0.4 * h or ch > 0.97 * h or area < 0.015 * h * h:
            continue
        if (y <= 1 and y + ch >= h - 1) or x <= 1 or x + cw >= w - 1:
            continue  # card edges, gaps and board borders
        if cw > 0.72 * ch and area < 0.3 * cw * ch:
            continue
        comp = labels == i
        if cw > 0.5 * ch:  # two touching digits, e.g. "10"
            cols = comp[:, x : x + cw].sum(axis=0)
            lo, hi = int(cw * 0.3), int(cw * 0.7)
            cut = x + lo + int(np.argmin(cols[lo:hi]))
            left, right = comp.copy(), comp.copy()
            left[:, cut:] = False
            right[:, :cut] = False
            parts += [[x, cut, left], [cut, x + cw, right]]
        else:
            parts.append([x, x + cw, comp])
    parts.sort(key=lambda p: p[0])
    merged = []
    for part in parts:  # pieces of one broken digit overlap horizontally
        if merged:
            last = merged[-1]
            overlap = min(part[1], last[1]) - part[0]
            if overlap > 0.6 * min(part[1] - part[0], last[1] - last[0]):
                last[1], last[2] = max(part[1], last[1]), part[2] | last[2]
                continue
        merged.append(part)
    out = []
    for x0, x1, comp in merged:
        x, y, cw, ch = cv2.boundingRect(comp.astype(np.uint8))
        out.append((x0, x1, gray[y : y + ch, x : x + cw], cw / ch))
    return out


def read_score(image):
    """Read (left, right) from a rectified BGR image of the two point cards."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parts = glyphs(gray)
    if not 2 <= len(parts) <= 4:
        return None
    digits = []
    for _, _, patch, aspect in parts:
        digit, dist = classify(patch, aspect)
        if dist > MAX_DISTANCE:
            return None
        digits.append(digit)
    gaps = [parts[i + 1][0] - parts[i][1] for i in range(len(parts) - 1)]
    for k in sorted(range(len(gaps)), key=lambda i: -gaps[i]):
        groups = digits[: k + 1], digits[k + 1 :]
        if all(_is_number(g) for g in groups):
            return _possible(groups)
    return None


def _is_number(digits):
    return len(digits) == 1 or (len(digits) == 2 and digits[0] == 1)


def _possible(groups):
    score = tuple(int("".join(map(str, g))) for g in groups)
    return None if max(score) > 11 and abs(score[0] - score[1]) > 2 else score


def _split(glyph, gray, labels):
    """Patches of a glyph, which may be two touching digits such as "10"."""
    x, y, w, h, index = glyph
    cuts = [0, w]
    if w > 0.5 * h:
        columns = (labels[y : y + h, x : x + w] == index).sum(axis=0)
        low, high = int(w * 0.25), int(w * 0.6)
        cuts.insert(1, low + int(np.argmin(columns[low:high])))
    return [
        (255 - gray[y : y + h, x + a : x + b], (b - a) / h)
        for a, b in zip(cuts, cuts[1:], strict=False)
    ]


def dark_numbers(image):
    """Digits of the left and right points of a dark board ``DARK_HEIGHT`` pixels high.

    The games are the two small digits in the middle. They tell where the board is, also
    when the camera has moved, and which big digits belong to each player.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    strokes = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((41, 41), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (strokes > 70).astype(np.uint8), connectivity=4
    )
    big, small = [], []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if 52 <= h <= 84 and 6 <= w <= 48 and area > 150:
            big.append((x, y, w, h, i))
        elif 30 <= h <= 48 and 6 <= w <= 27 and area > 90:
            small.append((x, y, w, h, i))

    def middle(glyph):
        return glyph[0] + glyph[2] / 2

    best = None
    for a in small:
        for b in small:
            if not 26 < middle(b) - middle(a) < 46:
                continue
            if abs(a[1] - b[1]) > 9 or abs(a[3] - b[3]) > 8:
                continue
            row = sorted(c for c in big if abs(c[1] - (a[1] + b[1]) / 2) < 16)
            left = [c for c in row if 18 < middle(a) - middle(c) < 72]
            right = [c for c in row if 18 < middle(c) - middle(b) < 72]
            if left and right and (best is None or len(left + right) > len(best[0] + best[1])):
                best = left, right
    if best is None:
        return None
    return [[patch for glyph in side for patch in _split(glyph, gray, labels)] for side in best]


def read_dark(image):
    """Read (left, right) from a rectified BGR image of a dark board and its surroundings."""
    groups = []
    for side in dark_numbers(image) or ():
        read = [classify(patch, aspect, DARK) for patch, aspect in side]
        if any(distance > MAX_DISTANCE for _, distance in read):
            return None
        groups.append([digit for digit, _ in read])
    return _possible(groups) if groups and all(map(_is_number, groups)) else None


def _order(quad):
    s, d = quad.sum(axis=1), np.diff(quad, axis=1).ravel()
    return np.array([quad[s.argmin()], quad[d.argmin()], quad[s.argmax()], quad[d.argmax()]])


def _candidates(gray, sat):
    tophat = cv2.morphologyEx(
        gray,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (int(ROI_HEIGHT * 1.3) | 1,) * 2),
    )
    ref = np.percentile(tophat, 99.5)
    mask = ((tophat > max(ref * 0.45, 45)) & (sat < 42)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not ROI_HEIGHT * 0.2 <= h <= ROI_HEIGHT * 1.2:
            continue
        if cv2.contourArea(contour) < 0.55 * w * h:
            continue
        fill = np.zeros_like(mask)
        cv2.drawContours(fill, [contour], -1, 1, -1)
        inside = gray[fill > 0]
        white = np.percentile(inside, 90)
        dark = (inside < white * 0.7).mean()
        if 0.06 < dark < 0.6 and white - np.percentile(inside, 5) >= 70:
            yield x, y, w, h, contour


def locate_cards(crop, centre):
    """Quad (tl, tr, br, bl) around the two white point cards nearest ``centre``."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1]
    cand = list(_candidates(gray, sat))
    best = None
    for i, a in enumerate(cand):
        for b in cand[i:]:
            if b is a:
                if not 1.1 < a[2] / a[3] < 2.6:
                    continue
                group = [a]
            else:
                left, right = sorted((a, b), key=lambda r: r[0])
                hh = max(left[3], right[3])
                overlap = min(left[1] + left[3], right[1] + right[3]) - max(left[1], right[1])
                gap = right[0] - (left[0] + left[2])
                if overlap < 0.6 * hh or not -0.1 * hh <= gap <= 0.35 * hh:
                    continue
                if min(left[3], right[3]) < 0.7 * hh:
                    continue
                if not all(0.4 < r[2] / r[3] < 1.6 for r in (left, right)):
                    continue
                group = [left, right]
            points = np.vstack([r[4] for r in group])
            x, y, w, h = cv2.boundingRect(points)
            dist = np.linalg.norm(np.array([x + w / 2, y + h / 2]) - centre) / ROI_HEIGHT
            score = w * h / (1 + 2 * dist)
            if best is None or score > best[0]:
                best = (score, points)
    if best is None:
        return None
    hull = cv2.convexHull(best[1])
    perimeter = cv2.arcLength(hull, True)
    for eps in np.linspace(0.02, 0.15, 14):
        quad = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(quad) == 4:
            break
    else:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    return _order(quad.reshape(4, 2).astype(np.float32))


def warp_cards(crop, quad, out_height=100, grow=0.06):
    centre = quad.mean(axis=0)
    quad = (centre + (quad - centre) * (1 + grow)).astype(np.float32)
    width = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    height = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    out_width = max(16, int(out_height * width / max(height, 1)))
    dst = np.float32(
        [[0, 0], [out_width - 1, 0], [out_width - 1, out_height - 1], [0, out_height - 1]]
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(crop, matrix, (out_width, out_height), flags=cv2.INTER_CUBIC)


class FrameReader:
    """Reads the score of full frames, tracking the cards around the calibrated quad."""

    def __init__(self, corners, margin=0.8):
        self.corners = np.asarray(corners, dtype=np.float64)
        self.margin = margin
        self.last = None  # last card quad, in frame pixels
        self.misses = 0

    def region(self, frame):
        h, w = frame.shape[:2]
        pts = self.corners * [w, h]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        size = hi - lo
        if min(size) < 4 or max(size) > min(size) * 10:
            raise ValueError("Revisa las esquinas del marcador")
        x0, y0 = np.maximum(lo - size * self.margin, 0).astype(int)
        x1, y1 = np.minimum(hi + size * self.margin, [w, h]).astype(int)
        scale = ROI_HEIGHT / size[1]
        crop = cv2.resize(
            frame[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        return crop, np.array([x0, y0]), scale, ((lo + hi) / 2 - [x0, y0]) * scale

    def __call__(self, frame):
        crop, offset, scale, centre = self.region(frame)
        quad = locate_cards(crop, centre)
        if quad is not None:
            score = read_score(warp_cards(crop, quad))
            if score is not None:
                self.last, self.misses = quad / scale + offset, 0
                return score
        if self.last is not None and self.misses < 25:  # occlusion: reuse the last cards
            self.misses += 1
            score = read_score(warp_cards(crop, ((self.last - offset) * scale).astype(np.float32)))
            if score is not None:
                return score
        try:
            return read_score(rectify_quad(frame, self.corners, 100))
        except ValueError:
            return None


class DarkReader:
    """Reads the score of full frames of a dark board, calibrated by its outer corners.

    ``shapes`` correct boards that are not the usual ones, or not marked as usual: how much
    narrower the left and right of the foot should be, and the size of the image to read.
    The first one with which something can be read counts.
    """

    def __init__(self, corners, shapes=()):
        self.corners = np.asarray(corners, dtype=np.float32)
        self.shapes = shapes

    def __call__(self, frame):
        h, w = frame.shape[:2]
        quad = _order(self.corners * np.float32([w, h])).astype(np.float32)
        if not self.shapes:
            return read_dark(warp_cards(frame, quad, DARK_HEIGHT, 0.5))
        foot = quad[2] - quad[3]
        for left, right, width, height in self.shapes:
            own = np.float32([quad[0], quad[1], quad[2] - foot * right, quad[3] + foot * left])
            image = warp_cards(frame, own, DARK_HEIGHT, 0.5)
            score = read_dark(cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC))
            if score:
                return score
        return None


# Feet of the board, widths and heights tried when it cannot be read as it is.
_FEET = [(0, 0), (0.08, 0), (0.16, 0), (0.24, 0), (0, 0.08), (0, 0.16), (0, 0.24), (0.1, 0.1)]
SHAPES = [(*f, w, h) for f in _FEET for w in (190, 220, 250, 280) for h in (214, 197, 180, 163)]
READS = 6  # of the frames tried, for one of those shapes to be believed


def dark_reader(cap, corners, tries=30):
    """The reader of a dark board, or None if it cannot be read as such."""
    reader = DarkReader(corners)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    read, crops = 0, []
    pts = reader.corners
    size = pts.max(axis=0) - pts.min(axis=0)
    low = np.clip(pts.min(axis=0) - size, 0, 1)
    high = np.clip(pts.max(axis=0) + size, 0, 1)
    for i in range(2 * tries):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames * (i % tries + 0.5 - i // tries / 2) / tries))
        ok, frame = cap.read()
        if not ok:
            continue
        if i < tries:
            read += reader(frame) is not None
            if read == 3:
                return reader
        h, w = frame.shape[:2]
        (x0, y0), (x1, y1) = (low * [w, h]).astype(int), np.ceil(high * [w, h]).astype(int)
        crops.append(frame[y0:y1, x0:x1].copy())
        inside = (pts * [w, h] - [x0, y0]) / [x1 - x0, y1 - y0]
    if not crops:
        return None

    def attempt(shape, some):
        reader = DarkReader(inside, [shape])
        return sum(reader(crop) is not None for crop in some)

    # A few frames are enough to leave out the shapes, or the boards, that make no sense.
    likely = [shape for shape in SHAPES if attempt(shape, crops[::4])]
    reads = sorted(((attempt(shape, crops), shape) for shape in likely), key=lambda r: -r[0])
    if not reads:
        return None
    good = [shape for read, shape in reads[:3] if read >= max(READS, reads[0][0] / 2)]
    return DarkReader(corners, good) if good else None


def finished(score):
    return max(score) >= 11 and abs(score[0] - score[1]) >= 2


def timeline(samples):
    history = deque(maxlen=9)
    previous = None
    for t, score in samples:
        history.append((t, score))
        if score is None or score == previous or Counter(s for _, s in history)[score] < 3:
            continue
        kind = "initial"
        if previous is not None:
            delta = tuple(a - b for a, b in zip(score, previous, strict=True))
            if finished(previous) and score == (0, 0):
                kind = "reset"
            elif not finished(previous) and delta in ((1, 0), (0, 1)):
                kind = "point"
            else:
                kind = "review"
                if Counter(s for _, s in history)[score] < 6:
                    continue
        yield dict(
            time=next(at for at, s in history if s == score),
            left=score[0],
            right=score[1],
            kind=kind,
            finished=finished(score),
        )
        previous = score
        history.clear()


def sample_scores(path: Path, corners, start: float = 0.0, end: float | None = None):
    """Yield (clip time, score or None) every ``SAMPLE_SEC`` between ``start`` and ``end``."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("No se pudo abrir el vídeo")
        reader = dark_reader(cap, corners) or FrameReader(corners)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        due = start
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if end is not None and t >= end:
                break
            if t < due:
                continue
            due = t + SAMPLE_SEC
            ok, frame = cap.retrieve()
            if ok:
                yield t, reader(frame)
    finally:
        cap.release()


def scan(path: Path, corners, start: float = 0.0, end: float | None = None):
    """Score changes between ``start`` and ``end`` (absolute clip seconds; None = to the end)."""
    if end is not None and end <= start:
        return []
    return list(timeline(sample_scores(path, corners, start, end)))
