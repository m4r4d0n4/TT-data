"""Where every point starts and ends, from the ball, the throw of the serve and the scoreboard.

First come the candidates: whenever the ball goes over the table for a while or somebody throws it
up and serves. Each one has the odds of being a point rather than a ball given back or the
warm-up. Then the scoreboard, which goes up once per point, says which of them count.
"""

from math import exp, hypot, log1p

import numpy as np

from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM
from .report import READABLE, completed, last_steps
from .scoreboard import finished
from .scoring import steps
from .strokes import HIPS, SHOULDERS, depth, path_of, straighten

ASPECT = 16 / 9
NET = TABLE_LENGTH_CM / 2
PAUSE = 2.0  # seconds without bounces that end a rally
HOLE = 3.2  # the same when the ball is seen flying from one end to the other meanwhile
REST = 1.0  # seconds without bounces before a throw that starts another rally
THROW = 14.0  # cm that the ball goes up at least when thrown to serve
USUAL = (0.8, 0.4)  # the clues of the throw when it cannot be told
SERVED = 1.3  # seconds from the end of the throw to a bounce, at most
# How much each clue counts to be a point: learnt from the scoreboards, see ``clues``.
WEIGHTS = (-3.92, 1.4, 1.07, 0.75, 1.63, 2.46, 1.89, 1.51)
# Seconds from the last bounce until the board changes: usual, spread and limit.
LAG, SPREAD, LATE = 4.0, 5.0, 28.0
MISSING, UNSHOWN = 5.0, 2.0  # cost of a point of the board without its rally
OPENING = 6  # points already played, at most, when the board of a game is first read
LATELY = 8.0  # seconds that the board may take to show the point before the last one
FINAL = 45.0  # seconds from the last change of a game to the serve of its last point
JUMP = 0.45  # trunks that two people move at once from one frame to the next when the video is cut
GAME = 60.0  # seconds between changes of the board while the same game goes on


def ruler(corners):
    """Height of the image, as a share, that one centimetre takes around the table."""
    at = np.array(corners, float) * [ASPECT, 1]
    sides = [np.linalg.norm(at[i] - at[(i + 1) % 4]) for i in range(4)]
    return max(
        sides[0] / TABLE_WIDTH_CM,
        sides[2] / TABLE_WIDTH_CM,
        sides[1] / TABLE_LENGTH_CM,
        sides[3] / TABLE_LENGTH_CM,
    )


def from_behind(corners):
    """Whether the table goes away from the camera instead of across the image."""
    far, near = np.mean(corners[:2], axis=0), np.mean(corners[2:], axis=0)
    across, down = np.abs(near - far) * [ASPECT, 1]
    return bool(down > across)


def throws(ball, cm):
    """When the ball goes up and down on the spot, as (start, end, height in cm)."""
    points = np.array(ball, float).reshape(-1, 3) * [1, ASPECT / cm, 1 / cm]
    found, first = [], 0
    while first < len(points) - 5:
        best = None
        for last in range(first + 5, len(points)):
            time, before = points[last, 0], points[last - 1, 0]
            if time - before > 0.14 or time - points[first, 0] > 1.6:
                break
            if time - points[first, 0] < 0.2:
                continue
            piece = points[first : last + 1]
            high, wide = np.ptp(piece[:, 2]), np.ptp(piece[:, 1])
            if high < THROW or wide > 0.45 * high + 4:
                continue
            since = piece[:, 0] - piece[0, 0]
            curve = np.polyfit(since, piece[:, 2], 2)
            miss = np.sqrt(np.mean((np.polyval(curve, since) - piece[:, 2]) ** 2))
            if miss < 2.5 and 450 < 2 * curve[0] < 1900:
                best = last, high
        if best:
            found.append((float(points[first, 0]), float(points[best[0], 0]), float(best[1])))
            first = best[0]
        else:
            first += 1
    return found


def travels(ball, along):
    """Flights from one end towards the other, as (start, end, share of the table, top speed)."""
    runs = []
    for (t0, x0, y0), (t1, x1, y1) in zip(ball, ball[1:], strict=False):
        dt = t1 - t0
        if dt > 0.2:
            continue
        speed = (along(x1, y1) - along(x0, y0)) / dt
        if not 0.35 < abs(speed) < 12:
            continue
        way = speed > 0
        if runs and runs[-1][4] == way and t0 - runs[-1][1] < 0.3:
            runs[-1][1] = t1
            runs[-1][2] += abs(speed) * dt
            runs[-1][3].append(abs(speed))
        else:
            runs.append([t0, t1, abs(speed) * dt, [abs(speed)], way])
    return [(a, b, far, float(np.median(fast))) for a, b, far, fast, _ in runs if far > 0.3]


def edits_of(poses):
    """Moments at which the video was cut: everybody jumps to another place at once."""
    jumps, before = [], None
    for frame in poses:
        now = []
        for joints in frame["people"]:
            trunk = [joints[i] for i in (*SHOULDERS, *HIPS)]
            if None not in trunk:
                trunk = np.array(trunk) * (16, 9)
                size = np.linalg.norm(trunk[:2].mean(axis=0) - trunk[2:].mean(axis=0))
                now.append((*trunk.mean(axis=0), max(size, 1e-3)))
        now = np.array(now).reshape(-1, 3)
        if before and frame["time"] - before[0] < 0.25 and min(len(before[1]), len(now)) > 1:
            a, b = before[1], now
            apart = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)
            # The second one who moves the most: one alone may be a wrong detection.
            jump = min(np.sort(apart.min(axis=k) / p[:, 2])[-2] for k, p in ((1, a), (0, b)))
            jumps.append((float(jump), (before[0] + frame["time"]) / 2))
        before = frame["time"], now
    # Only in a video with several clear ones, or a mistake would split a rally.
    if sum(jump > 1.3 * JUMP for jump, _ in jumps) < 3:
        return []
    return [time for jump, time in jumps if jump > JUMP]


def on_spot(group):
    """Leave out the bounces before the serve, which repeat the same place of the table."""
    while (
        len(group) > 1 and hypot(group[1]["x"] - group[0]["x"], group[1]["y"] - group[0]["y"]) < 50
    ):
        group = group[1:]
    return group


def groups_of(bounces, thrown, edits=()):
    """Bounces that belong together. The throw of a serve, or a cut, starts another group."""
    groups = []
    for b in sorted(bounces, key=lambda b: b["time"]):
        last = groups[-1][-1]["time"] if groups else -PAUSE
        serve = any(last + REST < start and end < b["time"] + 0.1 for start, end, _ in thrown)
        edited = any(last < t <= b["time"] for t in edits)
        if serve or edited or b["time"] - last >= PAUSE:
            groups.append([])
        groups[-1].append(b)
    return groups


def goes_on(one, following, moves):
    """Whether the ball kept crossing the table between two candidates, without a serve."""
    last, first = one["last"], following["serve"]
    return (
        first - last < HOLE
        and not following["thrown"]
        and any(a < first and z > last + 0.3 and far > 0.45 for a, z, far, _ in moves)
    )


def candidates(bounces, ball, corners, edits=()):
    """Everything that could be a point, with what is known about it."""
    # Seen from behind an end, any flight goes up and down the image like a throw.
    blind = from_behind(corners)
    thrown = [] if blind else throws(ball, ruler(corners))
    moves = travels(ball, depth(corners))
    flights = []
    for time, *_ in ball:
        if flights and time - flights[-1][1] < 0.4:
            flights[-1][1] = time
        else:
            flights.append([time, time])
    found, busy = [], -60.0
    for group in groups_of(bounces, thrown, edits):
        serves = [t for t in thrown if group[0]["time"] - SERVED < t[1] < group[0]["time"] + 0.1]
        serve = max(serves, key=lambda t: t[2], default=None)
        whole, group = group, group if serve else on_spot(group)
        weak = len(group) < 2 and not serve
        if weak and not any(
            m[0] < group[0]["time"] + 0.8 and m[1] > group[0]["time"] - 0.8 for m in moves
        ):
            busy = whole[-1]["time"]
            continue
        first, last = group[0]["time"], group[-1]["time"]
        start = next((a for a, b in flights if a <= first <= b), first)
        end = next((b for a, b in flights if a <= last <= b), last)
        start = max(0, min(first - 1, max(start - 0.4, first - 2.5)))
        if serve:
            start = max(0, min(start, serve[0] - 0.4))
        end = max(last + 1, min(end + 0.4, last + 2.5))
        since = max((t for t in edits if t <= first), default=0)
        start, end = max(start, since), min(end, min((t for t in edits if t > last), default=end))
        if found and start <= found[-1]["end"]:
            start = found[-1]["end"] = max(found[-1]["last"] + 0.3, min(start, found[-1]["end"]))
        found.append(
            dict(
                start=start,
                serve=first,
                end=end,
                last=last,
                hits=len(group),
                weak=weak,
                thrown=serve is not None,
                joined=False,
                clues=clues(group, serve, moves, first - busy, blind),
            )
        )
        if len(found) > 1:
            found[-1]["joined"] = since <= found[-2]["last"] and goes_on(*found[-2:], moves)
        busy = last
    return found


def clues(group, serve, moves, quiet, blind=False):
    """What tells a point from a ball given back, each between 0 and 1 or so."""
    halves = [b["y"] > NET for b in group]
    pairs = [
        a != b and 0.15 < y["time"] - x["time"] < 1.3
        for a, b, x, y in zip(halves, halves[1:], group, group[1:], strict=False)
    ]
    first = len(group) > 1 and halves[0] != halves[1]
    first = first and 0.15 < group[1]["time"] - group[0]["time"] < 0.9
    start = serve[0] if serve else group[0]["time"] - 0.6
    seen = [m for m in moves if start < m[1] and m[0] < group[-1]["time"] + 0.8]
    return [
        1.0,
        USUAL[0] if blind else float(serve is not None),
        USUAL[1] if blind else min(serve[2], 120) / 120 if serve else 0.0,
        float(first),
        log1p(sum(pairs)) / 2,
        log1p(len(seen)) / 2,
        min(max((m[3] for m in seen), default=0), 5) / 5,
        min(quiet, 8) / 8,
    ]


def odds(candidate, weights=WEIGHTS):
    """Probability of being a point, judging only by itself."""
    value = float(np.dot(candidate["clues"], weights))
    return min(0.995, max(0.005, 1 / (1 + exp(-value))))


def firm(scores, time, until, base, score):
    """When the board really changed: a misread may announce a point that comes later."""
    between = [s for s in scores if time <= s["time"] < until]
    back = [s["time"] for s in between if (s["left"], s["right"]) == base]
    again = (
        [s["time"] for s in between if (s["left"], s["right"]) == score and s["time"] > max(back)]
        if back
        else []
    )
    return again[0] if again else time


def changes_of(scores):
    """Changes of the board as (time, left, right, starts a game, is over after it).

    The point that ends a game is rarely shown: it has a ``time`` of None and comes next.
    """
    ends = {step[1]: (step[4], until) for step, until in last_steps(scores)}
    result, before, found = [], None, steps(scores)
    following = [step[1] for step in found[1:]] + [float("inf")]
    for (since, time, left, right, score), until in zip(found, following, strict=False):
        base = (score[0] - left, score[1] - right)
        if base != before and 0 < sum(base) <= OPENING:
            result.append((since, *base, True, False))  # the board was first read by then
        before = score
        over = time in ends and finished(score)
        shown = firm(scores, time, until, base, score)
        result.append((shown, left, right, base == (0, 0), over))
        final = completed(score) if time in ends else None
        if final:
            result.append((None, final[0] - score[0], final[1] - score[1], False, True))
    return result


def settle(found, changes, chances):
    """Which candidates made each change of the board, as a list of them for each change.

    The most likely reading of both lists, in order: a candidate may count for nothing and a
    point of the board may have gone unseen.
    """
    count = len(found)
    unused = [-np.log(1 - p) for p in chances]
    used = [-np.log(p) for p in chances]
    best, ways, shown = np.concatenate([[0.0], np.cumsum(unused)]), [], 0.0
    for time, left, right, *_ in changes:
        total = left + right
        # One row for each candidate taken so far for this change of the board.
        table = np.full((total + 1, count + 1), np.inf)
        back = np.zeros((total + 1, count + 1), int)
        table[0] = best
        for n in range(1, total + 1):
            table[n] = table[n - 1] + (UNSHOWN if time is None else MISSING)
            for i, one in enumerate(found, 1):
                price = np.inf
                if time is None:
                    if -LATELY < one["serve"] - shown < FINAL:
                        price = 0.0
                elif time > one["start"] + 0.7 and time - one["last"] <= LATE + 12 * (total - 1):
                    lag = time - one["last"]
                    late = ((lag - LAG) / SPREAD) ** 2 / 2 - min(lag, 0) / 2
                    price = min(late, 6) if n == total else 0.0
                price += table[n - 1][i - 1] + used[i - 1]
                if price < table[n][i]:
                    table[n][i], back[n][i] = price, 1
                skip = table[n][i - 1] + unused[i - 1]
                if skip < table[n][i]:
                    table[n][i], back[n][i] = skip, 2
        ways.append(back)
        best, shown = table[total], shown if time is None else time
    result, i = [], count
    for back in reversed(ways):
        n, taken = len(back) - 1, []
        while n:
            if back[n][i] == 2:
                i -= 1
                continue
            if back[n][i] == 1:
                i -= 1
                taken.append(i)
            n -= 1
        result.append(taken[::-1])
    return result[::-1]


def followed(one, changes):
    """Whether the board would have said that this was a point: it was being read by then."""
    shown = [c for c in changes if c[0] is not None]
    before = [c for c in shown if c[0] <= one["serve"]]
    after = [c for c in shown if c[0] > one["serve"]]
    if after and after[0][3]:
        return True  # nobody had scored yet
    if not after:
        return bool(before) and changes[-1][4]
    return bool(before) and after[0][0] - before[-1][0] < GAME


def rallies(bounces, trail, scores, corners, simple, poses=()):
    """The rallies of a match, with ``doubt`` in those that do not look like points.

    ``won`` is the side of the board that got the point, and ``pair`` the points that several
    rallies share when both sides scored and the order is not known. ``simple`` is a first
    grouping of the bounces, enough to know which way the table goes. ``poses`` tell where an
    edited video was cut.
    """
    corners, bounces = straighten(corners, bounces, simple)
    found = candidates(bounces, path_of(trail), corners, edits_of(poses))
    if not found:
        return []
    chances = [odds(c) for c in found]
    changes = changes_of(scores)
    settled = settle(found, changes, chances)
    # Several points at once are only believed if there is a rally for each.
    whole = [not c[3] or len(t) == c[1] + c[2] for c, t in zip(changes, settled, strict=True)]
    if not all(whole):
        changes = [c for c, fits in zip(changes, whole, strict=True) if fits or c[1] + c[2] == 1]
        settled = settle(found, changes, chances)
    if sum(map(len, settled)) < READABLE * len(found):
        changes, settled = [], []
    says = {}
    for (time, left, right, *_), taken in zip(changes, settled, strict=True):
        for i in taken:
            if left and right:
                says[i] = dict(pair=[time, left, right])
            else:
                says[i] = dict(won="left" if left else "right")
    result, before = [], None
    for i, (one, chance) in enumerate(zip(found, chances, strict=True)):
        if one["joined"] and before == i - 1 and not (i in says and i - 1 in says):
            # The same rally: the ball was not seen touching the table for a while.
            result[-1] |= dict(end=round(one["end"], 2), hits=result[-1]["hits"] + one["hits"])
            if i in says:
                result[-1].pop("doubt", None)
                result[-1] |= says[i]
                says[i - 1] = says[i]
            before = i
            continue
        if i not in says and (chance < 0.2 or one["weak"]):
            continue
        rally = {k: round(one[k], 2) for k in ("start", "serve", "end")} | dict(hits=one["hits"])
        if i in says:
            rally |= says[i]
        elif chance < 0.5 or followed(one, changes):
            rally["doubt"] = True
        result.append(rally)
        before = i
    return result
