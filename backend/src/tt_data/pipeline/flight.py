"""Flight of the ball in 3D, from where it is seen and the laws of motion.

A rally is a chain of nodes (hits, bounces, touches of the net) joined by free flights under
gravity and air drag, plus a small free push for the spin. Everything is fitted at once to the
image, so that the depth a single camera cannot see comes from the physics.
"""

from dataclasses import dataclass, replace

import numpy as np

from .calibration import NET_HEIGHT_CM, TABLE_LENGTH_CM, TABLE_WIDTH_CM
from .space import FLOOR, least_squares

GRAVITY = np.array([0, 0, -981.0])
DRAG = 0.00112  # 1/cm, for a 40 mm ball of 2.7 g
RADIUS = 2.0
MIDDLE = TABLE_LENGTH_CM / 2
PIXELS = 3.0  # precision of the detector in an image 1920 wide
SPIN = 300.0  # usual size of the push of the spin, cm/s2
REACH = 35.0  # cm from the feet to the racket, towards the table
FAR = 110.0  # cm from the feet: with the doubt about these, no hit is further
HAND = 15.0  # cm from the wrist to the ball when it is served, as seen from the camera
LOWEST = -45.0  # cm over the table: nobody hits the ball lower
# A flight is trusted if it is seen this many times and lands this close to the image.
SEEN, CLOSE = 4, 5.0


@dataclass(frozen=True)
class Node:
    kind: str  # hit, bounce, net or end
    time: float
    side: str  # near, far or net
    guessed: bool = False  # not detected, only supposed
    # Where the player stands (x, y) and the doubt about it, to know where a hit can be.
    stand: tuple | None = None
    # For a serve, where the wrist of the racket is, as far from the camera as the player.
    wrist: tuple | None = None


@dataclass(frozen=True)
class Flight:
    nodes: list
    points: np.ndarray
    times: np.ndarray
    pushes: np.ndarray
    cost: float
    errors: np.ndarray  # distance in pixels for each time the ball was seen
    seen: np.ndarray  # when it was seen

    def at(self, times):
        return along(self.points, self.times, self.pushes, np.asarray(times, dtype=float))

    def checks(self, scale=1.0):
        """For every flight between nodes: ``seen``, ``guess`` (hidden) or ``wrong``."""
        result = []
        for i, (a, b) in enumerate(zip(self.nodes, self.nodes[1:], strict=False)):
            inside = (self.seen >= self.times[i]) & (self.seen <= self.times[i + 1])
            over = self.clearance(i)
            blocked = over is not None and over < -5 and "net" not in (a.kind, b.kind)
            lost = self.unreachable(i) or self.unreachable(i + 1)
            if (lost or blocked and b.kind != "end") or (
                inside.sum() >= SEEN and np.median(self.errors[inside]) > CLOSE * scale
            ):
                result.append("wrong")
            else:
                result.append("seen" if inside.sum() >= SEEN else "guess")
        return result

    def unreachable(self, i):
        """Whether it is a hit too far from where the player stands to be true."""
        node = self.nodes[i]
        if node.kind != "hit" or not node.stand:
            return False
        gap = np.linalg.norm(self.points[i, :2] - node.stand[:2])
        return bool(gap > FAR + node.stand[2])

    def velocities(self, i):
        """Speed at the start and at the end of the flight that follows node ``i``."""
        span = max(self.times[i + 1] - self.times[i], 0.03)
        mean = (self.points[i + 1] - self.points[i]) / span
        turn = _pull(mean, self.pushes[i]) * span / 2
        return mean - turn, mean + turn

    def faces(self):
        """Direction faced by the racket at each hit, from how it changes that of the ball.

        Spin also deflects the ball, so it is only a hint. Returns {node: unit vector}.
        """
        result = {}
        for i, node in enumerate(self.nodes):
            if node.kind == "hit" and 0 < i < len(self.nodes) - 1:
                push = self.velocities(i)[0] - self.velocities(i - 1)[1]
                if np.linalg.norm(push) > 200:
                    result[i] = push / np.linalg.norm(push)
        return result

    def clearance(self, i):
        """How high the ball goes over the net in that flight, None if it does not cross."""
        ys = self.points[i : i + 2, 1] - MIDDLE
        if ys[0] * ys[1] >= 0:
            return None
        times = np.linspace(self.times[i], self.times[i + 1], 80)[1:-1]
        path = self.at(times)
        return float(path[np.argmin(np.abs(path[:, 1] - MIDDLE)), 2] - NET_HEIGHT_CM)


def _pull(mean, push):
    return GRAVITY - DRAG * np.linalg.norm(mean, axis=-1, keepdims=True) * mean + push


def along(points, times, pushes, when):
    i = np.clip(np.searchsorted(times, when, side="right") - 1, 0, len(points) - 2)
    span = np.maximum(np.diff(times), 0.03)[:, None]
    mean = np.diff(points, axis=0) / span
    pull = _pull(mean, pushes)
    start = mean - pull * span / 2
    t = (when - times[i])[:, None]
    return points[i] + start[i] * t + pull[i] * t * t / 2


def _place(camera, node, sights):
    """First guess of where a node is, from where the ball is seen by then."""
    near = sights[np.argmin(np.abs(sights[:, 0] - node.time))]
    y = {"near": TABLE_LENGTH_CM + 20, "far": -20.0, "net": MIDDLE}[node.side]
    if node.kind == "bounce":
        spot = camera.meet(near[1:], 2, RADIUS)
        inside = spot is not None and -30 < spot[0] < TABLE_WIDTH_CM + 30
        if inside and -30 < spot[1] < TABLE_LENGTH_CM + 30 and abs(near[0] - node.time) < 0.05:
            return spot
        return np.array([TABLE_WIDTH_CM / 2, 205.0 if node.side == "near" else 69.0, RADIUS])
    spot = camera.meet(near[1:], 1, y)
    if spot is None or abs(spot[2]) > 150 or abs(spot[0] - TABLE_WIDTH_CM / 2) > 250:
        return np.array([TABLE_WIDTH_CM / 2, y, 20.0])
    return spot


def _soft(rows, limit=3.0):
    """Residuals that grow slower from ``limit`` on."""
    size = np.linalg.norm(rows, axis=1, keepdims=True)
    bent = np.sqrt(np.maximum(2 * limit * size - limit**2, 0)) / np.maximum(size, 1e-6)
    return rows * np.where(size < limit, 1, bent)


def solve(camera, sights, nodes, scale=1.0, rounds=60):
    """Fit the chain of nodes to the sights: rows of (time, x, y) in pixels."""
    n = len(nodes)
    first = np.array([node.time for node in nodes])
    inside = (sights[:, 0] >= first[0]) & (sights[:, 0] <= first[-1])
    seen = sights[inside]
    if len(seen) < 3 or n < 2:
        return None
    kinds = np.array([node.kind for node in nodes])
    free = np.ones((n, 3), dtype=bool)
    free[kinds == "bounce", 2] = False
    base = np.array([_place(camera, node, sights) for node in nodes])
    held = int(free.sum())
    # Unknowns are scaled so that one unit is about the usual doubt of each.
    x0 = np.r_[base[free] / 10, np.zeros(n + 3 * (n - 1))]
    bounce, hit = kinds == "bounce", kinds == "hit"
    net, end = kinds == "net", kinds == "end"
    near = np.array([node.side == "near" for node in nodes])
    home = np.where(near, TABLE_LENGTH_CM, 0.0)
    hit_home = np.array([[TABLE_WIDTH_CM / 2, y] for y in home])
    hit_doubt = np.tile([100.0, 80.0], (n, 1))
    for i, node in enumerate(nodes):
        if node.stand:
            x, y, doubt = node.stand
            hit_home[i] = x, y + (-REACH if near[i] else REACH)
            hit_doubt[i] = doubt
    # The throw and the hit of a serve are easily taken one for the other.
    slack = np.array([0.12 if node.guessed else 0.1 if node.wrist else 0.04 for node in nodes])
    served = np.flatnonzero([node.wrist is not None for node in nodes])
    wrists = np.array([nodes[i].wrist for i in served]).reshape(-1, 3)
    looks = wrists - camera.position
    looks = looks / np.linalg.norm(looks, axis=1, keepdims=True)
    inner = np.flatnonzero(bounce[1:-1]) + 1
    sigma = PIXELS * scale

    def unpack(x):
        points = base.copy()
        points[free] = x[:held] * 10
        return points, first + x[held : held + n] / 50, x[held + n :].reshape(-1, 3) * 100

    def miss(x):
        points, times, pushes = unpack(x)
        return np.linalg.norm(
            camera.project(along(points, times, pushes, seen[:, 0])) - seen[:, 1:], axis=1
        )

    def function(x):
        points, times, pushes = unpack(x)
        span = np.maximum(np.diff(times), 0.03)[:, None]
        distance = camera.project(along(points, times, pushes, seen[:, 0])) - seen[:, 1:]
        size = np.linalg.norm(distance, axis=1) / sigma
        # Large misses are most likely another white thing, not the ball: they count less.
        weight = np.sqrt(np.where(size < 2, 1, (4 * size - 4) / np.maximum(size, 1e-6) ** 2))
        half = np.where(near, points[:, 1] - MIDDLE, MIDDLE - points[:, 1])
        # How far the wrist is from the camera is a guess, but not its direction.
        aside = points[served] - wrists
        aside = aside - (aside * looks).sum(axis=1, keepdims=True) * looks
        parts = [
            (distance / sigma * weight[:, None]).ravel(),
            (pushes / SPIN).ravel(),
            (times - first) / slack,
            np.minimum(0, np.diff(times) - 0.05) / 0.01,
            ((points[hit, :2] - hit_home[hit]) / hit_doubt[hit]).ravel(),
            (points[hit, 2] - 20) / 50,
            np.minimum(0, points[hit, 2] - LOWEST) / 10,
            _soft(aside / HAND).ravel(),
            np.maximum(0, np.abs(points[bounce, 0] - TABLE_WIDTH_CM / 2) - TABLE_WIDTH_CM / 2) / 4,
            np.maximum(0, half[bounce] - MIDDLE) / 4,
            np.minimum(0, half[bounce]) / 4,
            (points[net, 1] - MIDDLE) / 2,
            (points[net, 0] - TABLE_WIDTH_CM / 2) / 80,
            (points[net, 2] - 12) / 6,
            (points[end, 0] - TABLE_WIDTH_CM / 2) / 200,
            (points[end, 1] - MIDDLE) / 300,
            np.minimum(0, points[end, 2] - FLOOR) / 5,
        ]
        if len(inner):
            # A bounce keeps most of the speed and turns it upwards.
            mean = np.diff(points, axis=0) / span
            pull = _pull(mean, pushes)
            before = mean[inner - 1] + pull[inner - 1] * span[inner - 1] / 2
            after = mean[inner] - pull[inner] * span[inner] / 2
            parts.append(((after[:, :2] - 0.8 * before[:, :2]) / 70).ravel())
            parts.append((after[:, 2] + 0.85 * before[:, 2]) / 50)
        return np.concatenate(parts)

    x, cost = least_squares(function, x0, rounds)
    points, times, pushes = unpack(x)
    if (np.diff(times) <= 0).any():
        return None
    return Flight(list(nodes), points, times, pushes, float(cost), miss(x), seen[:, 0])


def _toss(camera, sights, serve, scale):
    """The throw of the ball before the serve, if it was seen."""
    start = serve.time
    for t in sights[sights[:, 0] < serve.time - 0.02, 0][::-1]:
        if start - t > 0.2 or t < serve.time - 1:
            break
        start = t
    while serve.time - start > 0.25:
        flight = solve(
            camera, sights, [Node("hit", start, serve.side, stand=serve.stand), serve], scale, 25
        )
        if flight and len(flight.seen) >= 6 and np.median(flight.errors) < 3.5 * scale:
            return [replace(flight.nodes[0], kind="toss")]
        start += 0.1
    return []


def retell(camera, sights, nodes, scale=1.0):
    """Flight of a rally whose hits and bounces are already known."""
    first = nodes[0]
    toss = _toss(camera, sights, first, scale) if first.kind == "hit" else []
    chain = [*toss, *nodes]
    plain = [replace(node, kind="hit") if node.kind == "toss" else node for node in chain]
    flight = solve(camera, sights, plain, scale, 80)
    return replace(flight, nodes=chain) if flight else None
