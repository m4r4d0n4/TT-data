"""What happened in a rally: which hits and bounces, and when, also those nobody saw.

Every legal sequence is considered at once: serve, bounce on both sides, hit, bounce, hit... until
the ball goes out, into the net or is not returned. Between two events the ball flies free, so for
each pair of moments the best flight is worked out (it is a linear problem) with its cost: how far
it goes from where the ball was seen, from the players and from the table. The cheapest sequence
is then found by dynamic programming.
"""

from dataclasses import dataclass

import numpy as np

from .calibration import NET_HEIGHT_CM, TABLE_LENGTH_CM, TABLE_WIDTH_CM

GRAVITY = np.array([0, 0, -981.0])
DRAG = 0.00112
MIDDLE = TABLE_LENGTH_CM / 2
SIGMA = 4.0  # precision of the detector, in pixels of an image 1920 wide
CAP = 6.0  # most that a sighting can cost: it may be another white thing
HEAD, TAIL = 3.0, 2.5  # the same before the serve and once the point is over
EVENT = 5.0  # what every event costs, so that they are not invented
DEAD = 2.5  # the same when the ball just keeps bouncing
NET = 8.0  # and one more for the net, which is not touched that often
MISSED = 20.0  # leaving out a hit that was seen in the image, and the same once it is over
LATE = 10.0
HANGING = 3.0  # not knowing what became of the last hit
BOUNCED = 6.0  # what a bounce seen in the image is worth
LONELY = 0.15  # what a sighting in line with no other is worth
SPIN = 400.0  # usual push of the spin, in cm/s2
# Kinds of event: serve, hit, first bounce of a serve, bounce, net, bounce on one's own side
# (a fault) and end. Each side is that of whoever hits or that of the table.
S, H, F, B, N, D, E = range(7)
NAMES = ("serve", "hit", "own", "bounce", "net", "dead", "end")
NEAR, FAR = SIDES = 0, 1
STEPS = [  # from, to, does the side change, shortest and longest time
    (S, F, False, 0.05, 0.6),
    (F, B, True, 0.1, 0.9),
    (H, B, True, 0.08, 1.5),
    (B, H, False, 0.04, 1.1),
    (H, E, False, 0.1, 0.9),
    (B, E, False, 0.1, 0.9),
    (H, N, False, 0.05, 0.7),
    (N, E, False, 0.08, 0.6),
    (N, B, True, 0.08, 0.6),
    (N, D, False, 0.05, 0.6),
    (H, D, False, 0.05, 0.5),
    (F, N, False, 0.05, 0.5),
    (D, E, False, 0.1, 0.6),
    (B, D, False, 0.08, 0.7),
    (D, D, False, 0.06, 0.6),
]
START = {S: 0.0, H: 12.0, B: 16.0}  # almost every rally is seen from the serve


@dataclass(frozen=True)
class Event:
    kind: int
    side: int
    time: float
    seen: bool  # the ball was seen right before or after


def moments(times, places, start, end, sounds=()):
    """Instants at which something may have happened: turns of the ball, gaps and sounds."""
    found = []
    for k in range(1, len(times)):
        a, b = times[k - 1], times[k]
        if b - a > 0.055:
            found += np.linspace(a, b, max(3, int(round((b - a) / 0.033)) + 1))[1:-1].tolist()
        before = _line(times, places, k - 1, -1)
        after = _line(times, places, k, 1)
        if before is None or after is None:
            found.append((a + b) / 2)
            continue
        (p, v), (q, w) = before, after
        turn = v - w
        if np.linalg.norm(turn) * 0.033 < 2.5:
            continue  # it goes on as it was
        # Where both lines come closest.
        hit = b + float((p + v * (b - a) - q) @ turn / (turn @ turn)) * -1
        found.append(float(np.clip(hit, a, b)))
    if len(times):
        found += np.arange(start, times[0], 0.05).tolist()
        found += np.arange(times[-1] + 0.03, end, 0.05).tolist()
        found += [times[0] - 0.02, times[-1] + 0.02]
    found = sorted(t for t in found if start <= t <= end)
    kept = []
    for t in found:
        if not kept or t - kept[-1] > 0.012:
            kept.append(t)
    # A sound tells the moment better than the image does.
    sounds = [t for t in sounds if start <= t <= end]
    kept = [t for t in kept if all(abs(t - s) > 0.02 for s in sounds)]
    return np.array(sorted([*kept, *sounds]))


def _line(times, places, k, way):
    """Position and speed of the ball around sighting ``k``, with those on one side only."""
    chosen = [k]
    for step in (1, 2):
        j = k + way * step
        if 0 <= j < len(times) and abs(times[j] - times[k]) < 0.034 * step + 0.02:
            chosen.append(j)
    if len(chosen) < 2:
        return None
    t = times[chosen] - times[k]
    v = (t - t.mean()) @ places[chosen] / ((t - t.mean()) @ (t - t.mean()))
    return places[chosen].mean(axis=0) - v * t.mean(), v


def trust(times, places, scale=1.0):
    """How much each sighting deserves to be believed, from 0 to 1.

    The ball moves smoothly, so a true sighting is in line with others around it. A lonely one,
    or one that stays still, is most likely a shoe or the badge of a shirt.
    """
    n = len(times)
    result = np.full(n, LONELY)
    for i in range(n):
        low, high = np.searchsorted(times, [times[i] - 0.14, times[i] + 0.14])
        others = np.array([k for k in range(low, high) if k != i])
        if len(others) < 2:
            continue
        j, k = np.triu_indices(len(others), 1)
        j, k = others[j], others[k]
        rate = (places[k] - places[j]) / (times[k] - times[j])[:, None]
        off = places[j] + rate * (times[i] - times[j])[:, None] - places[i]
        bend = np.abs((times[i] - times[j]) * (times[i] - times[k]))
        fits = np.linalg.norm(off, axis=1) < (4 + 2500 * bend) * scale
        fits &= np.linalg.norm(rate, axis=1) > 60 * scale
        # All the sightings of the group count: two agreeing pairs are three or more others.
        if fits.sum() >= 2:
            result[i] = 1.0
        elif fits.any():
            result[i] = (1 + LONELY) / 2
    return result


class Arcs:
    """Best free flight between every pair of moments."""

    def __init__(self, camera, sights, moments, scale, worth=None):
        self.at = moments
        n = len(moments)
        i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        span = moments[j] - moments[i]
        good = (span >= 0.04) & (span <= max(s[4] for s in STEPS))
        self.i, self.j, self.span = i[good], j[good], span[good]
        times = sights[:, 0]
        low = np.searchsorted(times, moments[self.i])
        high = np.searchsorted(times, moments[self.j])
        width = max(1, int((high - low).max(initial=1)))
        index = low[:, None] + np.arange(width)
        inside = index < high[:, None]
        index = np.minimum(index, len(times) - 1)
        worth = np.ones(len(times)) if worth is None else worth
        self.mask = inside * worth[index]  # how much each sighting counts
        self.tau = np.where(inside, times[index] - moments[self.i][:, None], 0.0)
        flat = (camera.straighten(sights[:, 1:3]) - camera.centre) / camera.focal
        r, t = camera.rotation, camera.translation
        rows = flat[:, :, None] * r[2] - r[:2]
        rest = flat * t[2] - t[:2]
        self.look, self.away = r[2], t[2]
        # For each sighting, what goes into the normal equations of a point: the matrix, its
        # product with the constant part, and both joined to be added up at once.
        square = np.einsum("nci,ncj->nij", rows, rows)
        slope = np.einsum("nci,nc->ni", rows, rest)
        size = np.einsum("nc,nc->n", rest, rest)
        joined = np.concatenate([square.reshape(-1, 9), slope, size[:, None]], axis=1)
        self.joined = joined[index]
        self.powers = np.stack([self.tau**p for p in range(5)], axis=1)
        self.unit = camera.focal / (SIGMA * scale)
        self.count = inside.sum(axis=1)
        m = len(self.i)
        self.pull = np.tile(GRAVITY, (m, 1))
        self.depth = np.full(m, float(r[2] @ [TABLE_WIDTH_CM / 2, MIDDLE, 20] + t[2]))[:, None]
        self.depth = np.repeat(self.depth, width, axis=1)
        self.weight = self.mask.copy()
        everywhere = np.arange(m)
        loose = np.array([[76, MIDDLE, 30.0]]), np.array([[100, 180, 60.0]])
        for _ in range(3):
            self._fit(everywhere, (*loose, *loose), learn=True)

    def _fit(self, some, prior, learn=False, reweight=False):
        """Least squares for some of the arcs with a prior for both ends."""
        tau, span = self.tau[some], self.span[some]
        pull = self.pull[some]
        w = self.weight[some] * (self.unit / self.depth[some]) ** 2
        joined = self.joined[some]
        # Sums over the sightings of the weight by each power of the time.
        sums = np.matmul(self.powers[some] * w[:, None], joined)
        blocks = sums[:, :, :9].reshape(-1, 5, 3, 3)
        slopes = sums[:, :, 9:12]
        m, k = len(some), np.arange(3)
        # Unknowns: place and speed at the start, and the push of the spin, each in its unit.
        a, b = np.zeros((m, 9, 9)), np.zeros((m, 9))
        share = (1.0, 1.0, 0.5)
        for p in range(3):
            drop = np.matmul(blocks[:, p + 2], pull[:, :, None])[:, :, 0] / 2
            b[:, 3 * p : 3 * p + 3] = -share[p] * (slopes[:, p] + drop)
            for q in range(3):
                part = blocks[:, p + q] * (share[p] * share[q])
                a[:, 3 * p : 3 * p + 3, 3 * q : 3 * q + 3] = part
        first, doubt, last, doubt2 = prior
        one, two = 1 / np.broadcast_to(doubt, (m, 3)) ** 2, 1 / np.broadcast_to(doubt2, (m, 3)) ** 2
        fall = pull * span[:, None] ** 2 / 2
        reach = [np.ones((m, 1)), span[:, None], span[:, None] ** 2 / 2]
        a[:, k, k] += one
        b[:, :3] += one * first
        for p in range(3):
            b[:, 3 * p : 3 * p + 3] += two * (last - fall) * reach[p]
            for q in range(3):
                a[:, 3 * p + k, 3 * q + k] += two * reach[p] * reach[q]
        a[:, 3 + k, 3 + k] += 1 / 1500.0**2
        a[:, 6 + k, 6 + k] += 1 / SPIN**2
        cover = np.linalg.inv(a)
        x = np.einsum("mij,mj->mi", cover, b)
        place, speed, push = x[:, :3], x[:, 3:6], x[:, 6:]
        bent = pull + push
        path = place[:, None] + speed[:, None] * tau[..., None]
        path = path + bent[:, None] * (tau**2 / 2)[..., None]
        far = np.maximum(path @ self.look + self.away, 50.0)
        # Distance to the sightings: |rows path + rest|^2, from the same products.
        full = joined[..., :9].reshape(*joined.shape[:2], 3, 3)
        size = (np.matmul(full, path[..., None])[..., 0] + 2 * joined[..., 9:12]) * path
        size = np.maximum(size.sum(axis=2) + joined[..., 12], 0) * (self.unit / far) ** 2
        if learn or reweight:
            self.weight[some] = self.mask[some] / (1 + size / CAP) ** 2
        if learn:
            self.depth[some] = far
            middle = speed + pull * span[:, None] / 2
            norm = np.minimum(np.linalg.norm(middle, axis=1, keepdims=True), 2500)
            self.pull[some] = GRAVITY - DRAG * norm * middle
        cost = (np.minimum(size, CAP) * self.mask[some]).sum(axis=1)
        cost = cost + ((push / SPIN) ** 2).sum(axis=1)
        return place, speed, push, cover, cost

    def _settle(self, some, prior):
        """The best of two starts: with the doubtful sightings already set aside, or with all."""
        learnt = self.weight[some].copy()
        first = self._fit(some, prior)
        self.weight[some] = self.mask[some]
        for _ in range(2):
            self._fit(some, prior, reweight=True)
        second = self._fit(some, prior)
        self.weight[some] = learnt
        worse = second[-1] > first[-1]
        for a, b in zip(second, first, strict=True):
            a[worse] = b[worse]
        return second

    def typed(self, some, prior):
        """Ends of the arcs, how sure they are, and their cost, for one kind of flight."""
        place, speed, push, cover, cost = self._settle(some, prior)
        span, pull = self.span[some][:, None], self.pull[some] + push
        last = place + speed * span + pull * span**2 / 2
        late = speed + pull * span
        k, m = np.arange(3), len(some)
        var = np.empty((4, m, 3))
        ends = np.concatenate([np.ones((m, 1)), span, span**2 / 2], axis=1)
        rates = np.concatenate([np.zeros((m, 1)), np.ones((m, 1)), span], axis=1)
        for row, axis in ((0, k), (1, 3 + k)):
            var[row] = cover[:, axis, axis]
        for row, factor in ((2, ends), (3, rates)):
            var[row] = sum(
                factor[:, [p]] * factor[:, [q]] * cover[:, 3 * p + k, 3 * q + k]
                for p in range(3)
                for q in range(3)
            )
        first, doubt, target, doubt2 = prior
        cost = cost + (((place - first) / doubt) ** 2).sum(axis=1)
        cost = cost + (((last - target) / doubt2) ** 2).sum(axis=1)
        return dict(
            place=place,
            speed=speed,
            last=last,
            late=late,
            pull=pull,
            span=span[:, 0],
            var=np.maximum(var, 0.1),
            cost=cost,
        )


def _prior(kind, side, stands):
    """Where the ball can be at an event: middle and doubt, one row per moment."""
    n = len(stands[side])
    near = side == NEAR
    if kind in (B, F, D):
        y = 205.0 if near else 69.0
        return np.tile([TABLE_WIDTH_CM / 2, y, 2.0], (n, 1)), np.tile([60.0, 55.0, 1.0], (n, 1))
    if kind == N:
        spot = [TABLE_WIDTH_CM / 2, MIDDLE, NET_HEIGHT_CM - 4]
        return np.tile(spot, (n, 1)), np.tile([80.0, 3.0, 6.0], (n, 1))
    if kind == E:
        spot = [TABLE_WIDTH_CM / 2, MIDDLE, 0.0]
        return np.tile(spot, (n, 1)), np.tile([250.0, 350.0, 120.0], (n, 1))
    middle, doubt = stands[side][:, :3].copy(), stands[side][:, 3:].copy()
    if kind == S:
        middle[:, 2] += 5
    return middle, doubt


def _outside(place, kind, side):
    """Cost of a bounce out of its half of the table, or of a hit at the other side of the net."""
    if kind in (S, H):
        y = place[:, 1] - MIDDLE if side == NEAR else MIDDLE - place[:, 1]
        return np.minimum((np.maximum(0, (0 if kind == S else 25) - y) / 8.0) ** 2, 60.0)
    if kind not in (B, F, D):
        return 0.0
    x = np.maximum(0, np.abs(place[:, 0] - TABLE_WIDTH_CM / 2) - TABLE_WIDTH_CM / 2)
    y = place[:, 1] if side == FAR else TABLE_LENGTH_CM - place[:, 1]
    y = np.maximum(0, -y) + np.maximum(0, y - MIDDLE)
    return np.minimum((x**2 + y**2) / 5.0**2, 60.0)


def _over(made, a, b):
    """Cost of going through the net, and of not being stopped by it."""
    if a == N and b in (D, E):
        return np.minimum((made["speed"][:, :2] ** 2).sum(axis=1) / 150.0**2, 30.0)
    if (a, b) not in ((H, B), (F, B), (H, E)):
        return 0.0
    place, speed, pull = made["place"], made["speed"], made["pull"]
    # Moment at which it gets to the net, from the average speed and one correction.
    whole = made["last"][:, 1] - place[:, 1]
    share = np.clip((MIDDLE - place[:, 1]) / np.where(np.abs(whole) < 1, 1, whole), 0, 1)
    t = share * made["span"]
    for _ in range(2):
        rate = speed[:, 1] + pull[:, 1] * t
        off = place[:, 1] + speed[:, 1] * t + pull[:, 1] * t**2 / 2 - MIDDLE
        t = np.clip(t - off / np.where(np.abs(rate) < 50, 50, rate), 0, made["span"])
    height = place[:, 2] + speed[:, 2] * t + pull[:, 2] * t**2 / 2
    crosses = (place[:, 1] - MIDDLE) * (made["last"][:, 1] - MIDDLE) < 0
    low = np.maximum(0, NET_HEIGHT_CM + 1 - height) * crosses
    return np.minimum((low / 5.0) ** 2, 40.0)


def _joint(kind, before, after):
    """Cost of joining flights: they must meet, and a bounce does not change everything."""
    gap = before["last"][:, None] - after["place"][None]
    doubt = before["var"][2][:, None] + after["var"][0][None] + 6.0**2
    cost = (gap**2 / doubt).sum(axis=2)
    if kind in (B, F, D):
        old, new = before["late"][:, None], after["speed"][None]
        doubt = before["var"][3][:, None] + after["var"][1][None]
        flat = (new[..., :2] - 0.8 * old[..., :2]) ** 2 / (doubt[..., :2] + 90.0**2)
        rise = (new[..., 2] + 0.85 * old[..., 2]) ** 2 / (doubt[..., 2] + 60.0**2)
        cost = cost + flat.sum(axis=2) + rise + 30 * (old[..., 2] > 0)
    return cost


def find(camera, sights, stands, start, end, scale=1.0, hints=(), landed=(), sounds=(), loud=None):
    """The cheapest stories of a rally, or None: one if the near side loses and one if the far.

    Each is a pair of cost and list of events. The last event is always at the side of whoever
    loses the point: the ball was not returned from there, or it was badly hit from there.

    ``sights`` are rows of (time, x, y) in pixels. ``stands`` tells for some moments and a side
    where a hit would be, rows of (x, y, z and the doubt of each). ``hints`` are (time, side) of
    hits seen in the image and ``landed`` the same for bounces. ``sounds`` are moments with a
    sharp noise and ``loud`` tells, for some moments, how much more likely an event is there
    because of what is heard.
    """
    if len(sights) < 6:
        return None
    at = moments(sights[:, 0], sights[:, 1:3], start, end, sounds)
    if len(at) < 3:
        return None
    worth = trust(sights[:, 0], sights[:, 1:3], scale)
    arcs = Arcs(camera, sights, at, scale, worth)
    where = {side: stands(at, side) for side in (NEAR, FAR)}
    times = sights[:, 0]
    # Worth of the sightings before each moment.
    before = np.r_[0, np.cumsum(worth)][np.searchsorted(times, at)]
    heard = np.zeros(len(at)) if loud is None else -np.asarray(loud(at))
    hinted = np.zeros((2, len(at)))
    for time, side in hints:
        close = np.abs(at - time) < 0.07
        hinted[side][close] = -4.0
        hinted[1 - side][close] = 3.0
    # Hits seen in the image clearly before each moment, and before or by then.
    struck = np.sort([time for time, _ in hints])
    early, late = np.searchsorted(struck, at - 0.1), np.searchsorted(struck, at + 0.1)
    dropped = np.zeros((2, len(at)))
    for time, side in landed:
        dropped[side][np.abs(at - time) < 0.05] = -BOUNCED
    groups = {}
    for a, b, swap, shortest, longest in STEPS:
        for side in (NEAR, FAR):
            other = 1 - side if swap else side
            fits = (arcs.span >= shortest) & (arcs.span <= longest)
            some = np.flatnonzero(fits)
            if not len(some):
                continue
            first, doubt = _prior(a, side, where)
            last, doubt2 = _prior(b, other, where)
            i, j = arcs.i[some], arcs.j[some]
            made = arcs.typed(some, (first[i], doubt[i], last[j], doubt2[j]))
            made["cost"] = made["cost"] + _outside(made["last"], b, other) + _over(made, a, b)
            if a in (S, H):
                made["cost"] = made["cost"] + _outside(made["place"], a, side)
            made["cost"] = made["cost"] + MISSED * np.maximum(0, early[j] - late[i])
            made |= dict(i=i, j=j)
            groups[a, side, b, other] = made
    # Best way to arrive at each arc; the arcs are visited by their first moment.
    into = {}
    for key, g in groups.items():
        into.setdefault(key[2:], []).append(key)
        g["best"] = np.full(len(g["cost"]), np.inf)
        g["from"] = np.full((len(g["cost"]), 2), -1)
        order = np.argsort(g["i"], kind="stable")
        for name in ("place", "speed", "last", "late", "cost", "i", "j"):
            g[name] = g[name][order]
        g["var"] = tuple(v[order] for v in g["var"])
        g["starts"] = np.searchsorted(g["i"], np.arange(len(at) + 1))
        g["ends"] = [np.flatnonzero(g["j"] == n) for n in range(len(at))]
    keys = list(groups)
    number = {key: k for k, key in enumerate(keys)}

    def toll(kind, side, n):
        if kind == E:
            return 0.0
        cost = DEAD if kind == D else EVENT
        if kind == N:
            return cost + NET + 0.4 * heard[n]
        return cost + heard[n] + (hinted if kind in (S, H) else dropped)[side][n]

    # What is left unexplained if the story ends at each moment.
    left = TAIL * (worth.sum() - before) + LATE * (len(struck) - late)
    for n in range(len(at)):
        arrived = {}
        for node, sources in into.items():
            parts = []
            for key in sources:
                g, some = groups[key], None
                some = g["ends"][n]
                some = some[np.isfinite(g["best"][some])]
                if len(some) > 60:
                    some = some[np.argsort(g["best"][some])[:60]]
                if len(some):
                    parts.append((key, some))
            if parts:
                arrived[node] = parts
        for key, g in groups.items():
            some = np.arange(g["starts"][n], g["starts"][n + 1])
            if not len(some):
                continue
            kind, side = key[:2]
            best = np.full(len(some), np.inf)
            source = np.full((len(some), 2), -1)
            if kind in START:
                best[:] = START[kind] + HEAD * before[n] + MISSED * early[n]
            after = dict(
                place=g["place"][some], speed=g["speed"][some], var=[v[some] for v in g["var"]]
            )
            for old, chosen in arrived.get((kind, side), ()):
                o = groups[old]
                back = {k: o[k][chosen] for k in ("last", "late")}
                back["var"] = [v[chosen] for v in o["var"]]
                total = o["best"][chosen][:, None] + _joint(kind, back, after)
                pick = total.argmin(axis=0)
                value = total[pick, np.arange(len(some))]
                better = value < best
                best[better] = value[better]
                source[better, 0] = number[old]
                source[better, 1] = chosen[pick[better]]
            g["best"][some] = best + g["cost"][some] + toll(kind, side, n)
            g["from"][some] = source
    return [_story(groups, keys, at, times, *_finish(groups, at, toll, left, end)) for end in SIDES]


def _finish(groups, at, toll, left, loser):
    """The cheapest way to end with the point lost at that side: cost, group and arc."""
    best = np.inf, None, -1
    for key, g in groups.items():
        kind, side = key[2:]
        if side != loser or kind in (S, F):
            continue
        price = np.array([toll(kind, side, n) for n in range(len(at))]) + left
        total = g["best"] + price[g["j"]] + (HANGING if kind == H else 0)
        k = int(total.argmin())
        if total[k] < best[0]:
            best = float(total[k]), key, k
    return best


def _story(groups, keys, at, times, cost, key, k):
    events = []
    while key:
        g = groups[key]
        events.append((*key[2:], g["j"][k]))
        source = g["from"][k]
        if source[0] < 0:
            events.append((*key[:2], g["i"][k]))
            break
        key, k = keys[source[0]], source[1]
    found = [
        Event(kind, side, float(at[n]), bool((np.abs(times - at[n]) < 0.05).any()))
        for kind, side, n in reversed(events)
    ]
    return cost, found
