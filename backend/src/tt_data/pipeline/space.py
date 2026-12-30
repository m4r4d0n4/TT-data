"""The camera of a match, worked out from the marks on the table.

World coordinates are centimetres: x across the table (0..152.5), y along it from the far end
(0) to the near one (274), as in ``calibration``, and z upwards from the playing surface.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .calibration import NET_HEIGHT_CM, TABLE_CORNERS_CM, TABLE_LENGTH_CM, TABLE_WIDTH_CM

FLOOR = -76.0


def least_squares(function, start, rounds=60):
    """Levenberg-Marquardt with numeric derivatives. Returns the solution and its cost."""
    x = np.asarray(start, dtype=float)
    damping, rest = 1e-2, function(x)
    cost = rest @ rest
    for _ in range(rounds):
        jacobian = np.empty((len(rest), len(x)))
        for i in range(len(x)):
            step = 1e-4 * max(1.0, abs(x[i]))
            moved = x.copy()
            moved[i] += step
            jacobian[:, i] = (function(moved) - rest) / step
        normal, slope = jacobian.T @ jacobian, jacobian.T @ rest
        for _ in range(8):
            try:
                change = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-9), -slope)
            except np.linalg.LinAlgError:
                damping *= 4
                continue
            tried = function(x + change)
            if tried @ tried < cost:
                break
            damping *= 4
        else:
            break
        gain = cost - tried @ tried
        x, rest, cost = x + change, tried, tried @ tried
        damping = max(damping / 5, 1e-9)
        if gain < 1e-6 * cost:
            break
    return x, cost


@dataclass(frozen=True)
class Camera:
    # World to camera. The world is left-handed (z upwards), so this includes a mirror.
    rotation: np.ndarray
    translation: np.ndarray
    focal: float
    centre: np.ndarray
    bend: float  # curvature of the lens, zero if straight lines look straight
    error: float  # average distance in pixels between the marks and where they should be

    @property
    def position(self):
        return -self.rotation.T @ self.translation

    def project(self, points):
        p = np.atleast_2d(points) @ self.rotation.T + self.translation
        flat = p[:, :2] / p[:, 2:]
        flat = flat * (1 + self.bend * np.minimum((flat**2).sum(axis=1), 1)[:, None])
        return flat * self.focal + self.centre

    def straighten(self, pixels):
        """Where those pixels would be with a lens that does not bend the image."""
        seen = (np.asarray(pixels, dtype=float) - self.centre) / self.focal
        flat = seen
        for _ in range(8):
            flat = seen / (1 + self.bend * np.minimum((flat**2).sum(axis=-1), 1)[..., None])
        return flat * self.focal + self.centre

    def ray(self, pixel):
        """Direction in the world of what is seen at that pixel."""
        x, y = (self.straighten(pixel) - self.centre) / self.focal
        way = np.array([x, y, 1.0]) @ self.rotation
        return way / np.linalg.norm(way)

    def meet(self, pixel, axis, value):
        """Point of the ray through ``pixel`` whose coordinate ``axis`` is ``value``."""
        way, start = self.ray(pixel), self.position
        if abs(way[axis]) < 1e-6:
            return None
        distance = (value - start[axis]) / way[axis]
        return start + way * distance if distance > 0 else None


def locate(corners, posts, width, height):
    """Camera from the table corners (far end first) and, if marked, where the net meets them.

    The marks are normalised to the size of the image.
    """
    size = np.array([width, height], dtype=float)
    marks = np.array(corners, dtype=float) * size
    world = np.c_[TABLE_CORNERS_CM, np.zeros(4)]
    centre = size / 2

    def lens(focal):
        return np.array([[focal, 0, centre[0]], [0, focal, centre[1]], [0, 0, 1.0]])

    best = None
    for focal in np.geomspace(0.3, 3.5, 100) * width:
        _, turns, moves, _ = cv2.solvePnPGeneric(
            world, marks, lens(focal), None, flags=cv2.SOLVEPNP_IPPE
        )
        for turn, move in zip(turns, moves, strict=True):
            seen = cv2.projectPoints(world, turn, move, lens(focal), None)[0][:, 0]
            error = float(np.square(seen - marks).sum())
            if best is None or error < best[0]:
                best = error, focal, turn.ravel(), move.ravel()
    _, focal, turn, move = best
    if posts:
        middle = np.array(
            [[0, TABLE_LENGTH_CM / 2, 0], [TABLE_WIDTH_CM, TABLE_LENGTH_CM / 2, 0]], dtype=float
        )
        net = np.array(posts, dtype=float) * size
        seen = cv2.projectPoints(middle, turn, move, lens(focal), None)[0][:, 0]
        if np.linalg.norm(seen - net) > np.linalg.norm(seen - net[::-1]):
            net = net[::-1]
        world, marks = np.r_[world, middle], np.r_[marks, net]

    def miss(x):
        seen = cv2.projectPoints(world, x[1:4], x[4:], lens(x[0] * width), None)[0][:, 0]
        return (seen - marks).ravel()

    x, cost = least_squares(miss, np.r_[focal / width, turn, move])
    rotation = cv2.Rodrigues(x[1:4])[0] @ np.diag([1, 1, -1.0])
    error = float(np.sqrt(cost / len(marks)))
    camera = Camera(rotation, x[4:], x[0] * width, centre, 0.0, error)
    if camera.position[2] <= 0 or camera.error > 0.02 * width:
        raise ValueError("Las marcas de la mesa no encajan con una mesa real")
    return camera


def moments(path, count):
    """Frames spread over the whole video."""
    video = cv2.VideoCapture(str(path))
    try:
        total = video.get(cv2.CAP_PROP_FRAME_COUNT)
        for i in range(count):
            video.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / count))
            ok, frame = video.read()
            if ok:
                yield frame
    finally:
        video.release()


def background(path, count=25):
    """The scene without the players: what is seen most of the time."""
    frames = list(moments(path, count))
    if not frames:
        raise ValueError("No se pudo leer el vídeo")
    return np.median(frames, axis=0).astype(np.uint8)


_X, _Y, _NET = TABLE_WIDTH_CM, TABLE_LENGTH_CM, NET_HEIGHT_CM
# White lines of the table, 2 cm wide at the edges, and tape on top of the net, with the round
# of the search in which each one joins. Seen from low down, the far edge nearly touches the
# tape of the net: it has to wait until the rest leaves no doubt about where it is.
LINES = [
    (0, np.array([[1, _Y - 1, 0], [_X - 1, _Y - 1, 0.0]])),
    (0, np.array([[1, 1, 0], [1, _Y - 1, 0.0]])),
    (0, np.array([[_X - 1, 1, 0], [_X - 1, _Y - 1, 0.0]])),
    (0, np.array([[_X / 2, 1, 0], [_X / 2, _Y - 1, 0.0]])),
    (1, np.array([[0, _Y / 2, _NET - 0.7], [_X, _Y / 2, _NET - 0.7]])),
    (4, np.array([[1, 1, 0], [_X - 1, 1, 0.0]])),
]


def _white_line(white, seen, reach, step):
    """Shift of each point of an expected line, across it, to the real one; NaN if unclear."""
    along = np.gradient(seen, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None] + 1e-9
    across = np.c_[-along[:, 1], along[:, 0]]
    steps = np.arange(-reach, reach + step / 2, step)
    grid = (seen[:, None] + across[:, None] * steps[:, None]).astype(np.float32)
    values = cv2.remap(white, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)
    # The line is nearly straight and close to where it is expected: among all the shifts and
    # slopes, take the brightest. Players, nets and lamps do not follow it for long.
    where = np.linspace(-1, 1, len(seen))
    capped = np.minimum(values, 60)
    rows, best = np.arange(len(seen)), None
    for a in range(0, len(steps), 2):
        for b in range(0, len(steps), 2):
            path = np.clip(np.round(a + (b - a) * (where + 1) / 2).astype(int), 0, len(steps) - 1)
            total = capped[rows, path].sum()
            if best is None or total > best[0]:
                best = total, path
    window = max(2, round(2 / step))
    shift = np.full(len(seen), np.nan)
    for i, middle in enumerate(best[1]):
        low = max(0, middle - window)
        part = values[i, low : middle + window + 1]
        if part.max() > 12:
            shift[i] = steps[low + int(part.argmax())]
    return shift, across


def refine(camera, image, corners):
    """Correct small errors of the marks with the white lines of the table and the net."""
    height, width = image.shape[:2]
    scale = width / 1920
    size = max(3, round(9 * scale)) | 1
    white = cv2.morphologyEx(image.min(axis=2), cv2.MORPH_TOPHAT, np.ones((size, size), np.uint8))
    white = cv2.GaussianBlur(white, (0, 0), 0.8).astype(np.float32)
    # The first search follows the marks themselves; the next ones, the camera.
    marked = cv2.getPerspectiveTransform(
        TABLE_CORNERS_CM.astype(np.float32), np.float32(corners) * np.float32([width, height])
    )
    tips = np.c_[TABLE_CORNERS_CM, np.zeros(4)]
    placed = np.array(corners) * [width, height]
    first, step = camera, 0.5 * max(scale, 0.5)
    for turn_number, reach in enumerate((16, 14, 8, 5, 4, 3)):
        world, pixels, ways = [], [], []
        for since, (a, b) in LINES:
            if turn_number < since:
                continue
            spots = a + (b - a) * np.linspace(0.03, 0.97, 60)[:, None]
            if turn_number:
                seen = camera.project(spots)
            else:
                seen = cv2.perspectiveTransform(spots[None, :, :2], marked.astype(float))[0]
            shift, across = _white_line(white, seen, reach * scale, step)
            keep = np.isfinite(shift)
            if keep.sum() < 15:
                continue
            world.append(spots[keep])
            pixels.append((seen + across * np.nan_to_num(shift)[:, None])[keep])
            ways.append(across[keep])
        if len(world) < 3:
            return first
        share = np.concatenate([np.full(len(w), len(w) ** -0.5) for w in world])
        world, pixels, ways = map(np.concatenate, (world, pixels, ways))
        turn = cv2.Rodrigues(camera.rotation @ np.diag([1, 1, -1.0]))[0].ravel()
        start = np.r_[camera.focal / 1000, turn, camera.translation / 100, camera.bend]

        def build(x):
            rotation = cv2.Rodrigues(x[1:4])[0] @ np.diag([1, 1, -1.0])
            return Camera(rotation, x[4:7] * 100, x[0] * 1000, first.centre, x[7], 0.0)

        def miss(x, build=build, world=world, pixels=pixels, ways=ways, share=share):
            gap = ((build(x).project(world) - pixels) * ways).sum(axis=1) / scale
            soft = np.sign(gap) * np.sqrt(2 * (np.sqrt(1 + gap**2 / 4) - 1) * 4)
            # The marks say where the lines end, which the lines themselves do not.
            ends = (build(x).project(tips) - placed).ravel() / (12 * scale)
            return np.r_[soft * share * 4, ends, x[7] / 0.08]

        x, _ = least_squares(miss, start)
        camera = build(x)
        gap = np.abs(((camera.project(world) - pixels) * ways).sum(axis=1))
        camera = replace(camera, error=float(np.median(gap)))
    near_marks = np.linalg.norm(camera.project(tips) - placed, axis=1)
    good = camera.position[2] > 0 and camera.error < 2.5 * max(scale, 0.5)
    return camera if good and near_marks.max() < 60 * scale else first
