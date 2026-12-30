"""Every shot of the match and what became of it, from the stories of the rallies."""

import numpy as np

from . import flight, report, story
from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM

NET = TABLE_LENGTH_CM / 2
SAME_HIT = 0.3  # seconds between a hit of the story and the stroke seen in the image
SAME_SPIN = 0.08  # seconds between a hit of the story and its spin estimate
USELESS = 0.45  # share of flights that do not fit the image, from which a rally is left out
SPEEDS = (5, 170)  # km/h, what is believable
STEP, LONGEST = 0.01, 1.0  # seconds, to follow a ball nobody touches until it falls
WIDEST, FARTHEST = 200, 300  # cm out of the table: further than that it is not believed
DOUBT, BESIDE = (
    40,
    6,
)  # cm: how far inside a ball that was out may seem to fall, and where it is put


def seen_from(x, y, side):
    """A place of the table for whoever is at that end: from their left, and from the net."""
    if side == "near":
        return [round(float(x), 1), round(float(abs(y - NET)), 1)]
    return [round(float(TABLE_WIDTH_CM - x), 1), round(float(abs(NET - y)), 1)]


def fall(path, i):
    """Where the flight after node ``i`` comes down to the height of the table, or None."""
    times = np.arange(path.times[i], path.times[i + 1], STEP)
    places = path.at(times)
    down = np.flatnonzero((places[:-1, 2] >= flight.RADIUS) & (places[1:, 2] < flight.RADIUS))
    if len(down):
        return places[down[-1] + 1]
    place, speed = path.points[i + 1].copy(), path.velocities(i)[1].copy()
    if place[2] < flight.RADIUS:
        return None  # it was always under the table
    for _ in range(round(LONGEST / STEP)):
        speed += flight._pull(speed, path.pushes[i]) * STEP
        place += speed * STEP
        if place[2] < flight.RADIUS:
            return place
    return None


def missed(path, nodes, i, ends, side):
    """Where a lost ball goes, seen by whoever hits: from their left, and from the net.

    A ball to the net is at 0 from it. One that was out but seems to fall on the table, by little,
    is put just past the closest edge. None if there is no telling.
    """
    if ends == "net":
        # Without a touch of the net, it is where it falls after it or before reaching it.
        place = next((n["at"] for n in nodes[i + 1 :] if n["event"] in ("net", "dead")), None)
        if place is None:
            return None
        across = min(max(place[0], 0), TABLE_WIDTH_CM)
        return [seen_from(across, NET, side)[0], 0.0]
    place = fall(path, i)
    if place is None:
        return None
    x, y = place[:2]
    past = NET - y if side == "near" else y - NET
    if past <= 0 or past > NET + FARTHEST or max(-x, x - TABLE_WIDTH_CM) > WIDEST:
        return None
    if 0 <= x <= TABLE_WIDTH_CM and past <= NET:
        beyond = -BESIDE if side == "near" else TABLE_LENGTH_CM + BESIDE
        edges = [
            (x, (-BESIDE, y)),
            (TABLE_WIDTH_CM - x, (TABLE_WIDTH_CM + BESIDE, y)),
            (NET - past, (x, beyond)),
        ]
        gap, (x, y) = min(edges)
        if gap > DOUBT:
            return None
    return seen_from(x, y, side)


def of_rally(index, stories, strokes, side, winner, spins=()):
    """Shots of a rally, and who won it according to them if that is clear.

    ``winner`` is "me", "rival" or None. Places are seen by whoever hits, except ``came``, where
    the ball bounced before, which is seen by whoever has to return it: the same person. ``miss``
    is where a lost ball goes.
    """
    told, loser = story.pick(stories, report.end_of(winner, side))
    if told is None or told["checks"].count("wrong") > USELESS * len(told["checks"]):
        return [], None
    path = story.unpack(told)
    nodes = told["nodes"]
    hits = [i for i, n in enumerate(nodes) if n["event"] in ("serve", "hit")]
    result = []
    for k, i in enumerate(hits):
        until = hits[k + 1] if k + 1 < len(hits) else len(nodes)
        after = range(i + 1, until)
        landed = next((j for j in after if nodes[j]["event"] == "bounce"), None)
        before = nodes[hits[k - 1] + 1 : i] if k else nodes[:i]
        came = next((n for n in reversed(before) if n["event"] == "bounce"), None)
        end = nodes[i]["side"]
        near = [
            s
            for s in strokes
            if s["side"] == end and s["kind"] and abs(s["time"] - nodes[i]["time"]) < SAME_HIT
        ]
        stroke = min(near, key=lambda s: abs(s["time"] - nodes[i]["time"]), default=None)
        kind = "serve" if nodes[i]["event"] == "serve" else stroke and stroke["kind"]
        spin_hit = (
            min(
                (s for s in spins if abs(s["time"] - nodes[i]["time"]) < SAME_SPIN),
                key=lambda s: abs(s["time"] - nodes[i]["time"]),
                default=None,
            )
            if nodes[i]["event"] == "hit"
            else None
        )
        if landed is not None:
            ends = "in"
        elif loser is None and k + 1 == len(hits):
            ends = None  # nobody knows
        elif any(nodes[j]["event"] in ("net", "dead", "own") for j in after):
            ends = "net"
        else:
            ends = "out" if len(after) else None
        shot = dict(
            rally=index,
            time=nodes[i]["time"],
            mine=end == side,
            kind=kind,
            land=landed and seen_from(*nodes[landed]["at"][:2], end),
            guess=landed is not None and nodes[landed]["guessed"],
            came=came and seen_from(*came["at"][:2], end),
            ends=ends,
            miss=missed(path, nodes, i, ends, end)
            if ends in ("net", "out") and told["checks"][i] == "seen"
            else None,
            last=k + 1 == len(hits),
            speed=None,
            spin=spin_hit["spin"] if spin_hit else None,
        )
        if landed == i + 1 and told["checks"][i] == "seen" and nodes[i]["event"] == "hit":
            speed = float(np.linalg.norm(path.velocities(i)[0])) * 0.036
            shot["speed"] = round(speed) if SPEEDS[0] < speed < SPEEDS[1] else None
        result.append(shot)
    won = None if loser is None else "rival" if loser == side else "me"
    return result, won


def of_match(told, data, strokes, results, spins=None):
    """Shots of all the rallies that count, and the likely winner of those without one."""
    by_rally = {}
    for stroke in strokes:
        by_rally.setdefault(stroke["rally"], []).append(stroke)
    spins_by_rally = {}
    for item in spins or ():
        spins_by_rally.setdefault(item["rally"], []).append(item)
    found, guesses = [], {}
    for index, stories in enumerate(told["rallies"]):
        winner = results[index][0]
        if winner == "none":
            continue
        side = data["sides"][index]
        shots, won = of_rally(
            index,
            stories,
            by_rally.get(index, []),
            side,
            winner,
            spins=spins_by_rally.get(index, ()),
        )
        found += shots
        if won and not winner:
            guesses[index] = won
    return found, guesses


def faced(shots):
    """Every opponent ball that landed on the user's side and whether the user missed it."""
    items = []
    for i, ball in enumerate(shots):
        if ball["mine"] or not ball.get("land"):
            continue
        nxt = shots[i + 1] if i + 1 < len(shots) else None
        if not nxt or nxt["rally"] != ball["rally"] or not nxt["mine"]:
            if not (ball.get("last") and ball.get("ends") == "in"):
                continue
            how = "none"
        else:
            how = nxt["ends"] if nxt.get("ends") in ("net", "out") else "back"
        items.append(
            dict(
                rally=ball["rally"],
                time=ball["time"],
                land=ball["land"],
                speed=ball.get("speed"),
                spin=ball.get("spin"),
                how=how,
            )
        )
    return items
