"""Who hits the ball, when and with which side, from a stored analysis (no GPU needed)."""

from bisect import bisect_left
from math import hypot

import cv2
import numpy as np

from . import gesture
from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM, zone_of
from .frames import read_frame
from .player_finder import signature_from_box, similarity
from .scoring import BREAK, servers

ASPECT = 16 / 9
# How far from a toss-up the odds of a forehand must be, or the guess is shown as doubtful.
SURE = 0.2
# Seconds the ball needs at the very least to get across, and usually after a serve bounces.
CROSSING, SERVE_FLIGHT = 0.2, 0.25
# Seconds from a serve to its return: hardly ever less, and about how much on average.
RETURN_MIN, RETURN = 0.35, 0.7
# How different the two looks of each end must be, in deviations, to say that players changed.
APART = 4.0
SHOULDERS, HIPS, WRISTS = (5, 6), (11, 12), (9, 10)


def table_turned(bounces, rallies):
    """True when the corners were marked starting from the wrong one.

    Consecutive bounces of a rally cross the net, so they differ mostly along the table.
    """
    moves = []
    for rally in rallies:
        group = [b for b in bounces if rally["serve"] - 0.01 <= b["time"] <= rally["end"]]
        for a, b in zip(group, group[1:], strict=False):
            if 0.2 < b["time"] - a["time"] < 1.3:
                moves.append(
                    (
                        abs(a["x"] - b["x"]) / TABLE_WIDTH_CM,
                        abs(a["y"] - b["y"]) / TABLE_LENGTH_CM,
                    )
                )
    if len(moves) < 12:
        return False
    across, along = np.median(moves, axis=0)
    return bool(across > 1.3 * along)


def straighten(corners, bounces, rallies):
    """Corners and bounces with the far end first, whatever corner was marked first."""
    if not table_turned(bounces, rallies):
        return list(corners), bounces
    # Of the two quarter turns, the far end is the one higher up in the image.
    left = [*corners[1:], corners[0]]
    right = [corners[3], *corners[:3]]
    one = left[0][1] + left[1][1] < right[0][1] + right[1][1]
    fixed = []
    for b in bounces:
        u, v = b["x"] / TABLE_WIDTH_CM, b["y"] / TABLE_LENGTH_CM
        x, y = (v, 1 - u) if one else (1 - v, u)
        x, y = x * TABLE_WIDTH_CM, y * TABLE_LENGTH_CM
        fixed.append(dict(b, x=x, y=y, zone=zone_of(x, y)))
    return left if one else right, fixed


def path_of(trail):
    """One ball position per instant, from the overlapping three-point tracks."""
    points = {}
    for piece in trail:
        if not piece.get("estimated"):
            points[piece["time"]] = piece["track"][1]
    return sorted((t, p[0], p[1]) for t, p in points.items())


def depth(corners):
    """Function giving how far along the table an image point is: 0 far end, 1 near end."""
    far, near = np.mean(corners[:2], axis=0), np.mean(corners[2:], axis=0)
    axis = near - far
    if abs(axis[0]) > 0.08:
        axis = np.array([axis[0], 0.0])  # height only disturbs the vertical coordinate
    length = float(axis @ axis)
    return lambda x, y: float((np.array([x, y]) - far) @ axis) / length


def hits(ball, along, rally):
    """Instants where the ball turns back towards the other end: (time, x, y, side).

    ``side`` is the end of the table of whoever hits: near or far from the camera.
    """
    start = bisect_left(ball, (rally["start"] - 0.5,))
    end = bisect_left(ball, (rally["end"] + 0.3,))
    points = [(t, along(x, y), x, y) for t, x, y in ball[start:end]]
    runs = []
    for a, b in zip(points, points[1:], strict=False):
        dt = b[0] - a[0]
        speed = (b[1] - a[1]) / dt
        if dt > 0.2 or not 0.35 < abs(speed) < 12:
            continue
        way = 1 if speed > 0 else -1
        if runs and runs[-1][0] == way and a[0] - runs[-1][2][0] < 0.6:
            runs[-1][2] = b
        else:
            runs.append([way, a, b])
    crossings = []
    for way, a, b in runs:
        if abs(b[1] - a[1]) < 0.3:
            continue  # wobble of a held ball or a stray detection
        if crossings and crossings[-1][0] == way:
            crossings[-1][2] = b
        else:
            crossings.append([way, a, b])
    found = []
    for i, (way, a, _) in enumerate(crossings):
        time, _, x, y = a
        if i:
            before = crossings[i - 1][2]
            if a[0] - before[0] > 1.2:
                continue
            time = (before[0] + a[0]) / 2
            x, y = (before[2] + a[2]) / 2, (before[3] + a[3]) / 2
        found.append((time, x, y, "far" if way > 0 else "near"))
    return plausible(found)


def plausible(strikes):
    """Drop the back and forth of a badly tracked ball, too quick to be two strokes."""
    kept = []
    for strike in strikes:
        if kept and strike[0] - kept[-1][0] <= CROSSING:
            if len(kept) > 1:
                kept.pop()
                continue
            # The first flight was only seen at its end, so the ball was hit earlier.
            first = kept.pop()
            kept.append((max(0, strike[0] - SERVE_FLIGHT), *first[1:]))
        kept.append(strike)
    return kept


def distance(a, b):
    return hypot((a[0] - b[0]) * ASPECT, a[1] - b[1])


def player_at(poses, times, along, time, x, y, side):
    """Skeleton at that end of the table whose hand is closest to the ball around the hit."""
    best = None
    first = bisect_left(times, time - 0.16)
    for frame in poses[first : bisect_left(times, time + 0.16)]:
        for joints in frame["people"]:
            if any(joints[i] is None for i in SHOULDERS):
                continue
            a, b = (joints[i] for i in SHOULDERS)
            hips = [joints[i] for i in HIPS if joints[i]]
            middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            if (along(*middle) > 0.5) != (side == "near"):
                continue
            size = distance(middle, hips[0]) if hips else 2 * distance(a, b)
            reach = [joints[i] for i in WRISTS if joints[i]] or [middle]
            gap = min(distance(p, (x, y)) for p in reach) / max(size, 0.02)
            gap += abs(frame["time"] - time)
            if best is None or gap < best[0]:
                best = (gap, joints, size)
    return best if best and best[0] < 2.5 else None


def above(joints):
    """Point just over the head of the player."""
    (ax, ay), (bx, by) = (joints[i] for i in SHOULDERS)
    x, y = (ax + bx) / 2, (ay + by) / 2
    faces = [j for j in joints[:5] if j]
    x = faces[0][0] if faces else x
    hips = [joints[i] for i in HIPS if joints[i]]
    torso = abs(hips[0][1] - y) if hips else 0.15
    return [round(x, 4), round(max(0.0, y - 0.8 * torso), 4)]


def body_box(joints):
    points = [joints[i] for i in (*SHOULDERS, *HIPS, 13, 14) if joints[i]]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    pad = 0.25 * (max(ys) - min(ys))
    return min(xs) - pad / 2, min(ys) - pad, max(xs) + pad / 2, max(ys) + pad


def look(frame, joints):
    """Signature of the clothes of a player, or None if too small."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = body_box(joints)
    return signature_from_box(
        frame, (max(0, int(x1 * w)), max(0, int(y1 * h)), int(x2 * w), int(y2 * h))
    )


def looks(frame, joints, references):
    sig = look(frame, joints)
    return max((similarity(sig, r) for r in references), default=None) if sig else None


def guess_initial_side(path, corners, references, weights, duration=None):
    """Guess whether the user starts at ``'near'`` or ``'far'`` using saved references.

    Samples a few frames from the opening minutes (before any change of ends), runs the fast
    pose model, and compares the two players closest to each end of the table against the user's
    clothing references. Returns ``None`` when references/weights are missing or ambiguous.
    """
    marks = []
    for video, time, box in references:
        try:
            frame, _ = read_frame(video, time)
        except (OSError, ValueError):
            continue
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        sig = signature_from_box(frame, (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)))
        if sig:
            marks.append(sig)
    if not marks or len(corners) != 4:
        return None

    from . import pose

    along = depth(corners)
    ends = dict(far=np.mean(corners[:2], axis=0), near=np.mean(corners[2:], axis=0))
    limit = min(float(duration or 0.0), 240.0)
    sample_times = [limit * f for f in (0.15, 0.30, 0.45, 0.60)] if limit > 2.0 else [0.0]

    leads = []
    for t in sample_times:
        try:
            frame, _ = read_frame(path, t)
            people = pose.estimate(frame, weights, True, pose.QUICK)
        except (ImportError, OSError, RuntimeError, ValueError):
            return None
        chosen = {}
        for person in people:
            joints = person["joints"]
            if any(joints[i] is None for i in SHOULDERS):
                continue
            a, b = (joints[i] for i in SHOULDERS)
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            pos = along(*mid)
            if not -0.9 <= pos <= 1.9:
                continue
            side = "near" if pos > 0.5 else "far"
            gap = distance(mid, ends[side])
            if gap > 0.55:
                continue
            if side not in chosen or gap < chosen[side][0]:
                chosen[side] = (gap, joints)
        if "near" in chosen and "far" in chosen:
            near_score = looks(frame, chosen["near"][1], marks)
            far_score = looks(frame, chosen["far"][1], marks)
            if near_score is not None and far_score is not None:
                leads.append(near_score - far_score)

    if not leads:
        return None
    mean = float(np.mean(leads))
    if abs(mean) < 0.04:
        return None
    return "near" if mean > 0 else "far"


def serving_side(strikes, landed):
    """Who served, judging by what is seen first: the return or the two serve bounces."""
    if not strikes or not landed:
        return None
    hit, side = strikes[0][0], strikes[0][3]
    if 0 <= hit - landed[0][0] < SERVE_FLIGHT:
        return side  # too soon for a return: this is the serve on its way
    if len(landed) > 1 and landed[0][1] != landed[1][1]:
        apart = landed[1][0] - landed[0][0]
        if apart < 0.8 and not landed[0][0] < hit < landed[1][0]:
            return landed[0][1]
    if hit - landed[0][0] > 0.8:
        return side  # too late for a return: one stroke in between was missed
    return "far" if side == "near" else "near"


def detect(ball, poses, corners, rallies, bounces):
    times = [p["time"] for p in poses]
    along = depth(corners)
    found = []
    for index, rally in enumerate(rallies):
        strikes = hits(ball, along, rally)
        landed = [
            (b["time"], "far" if b["y"] < TABLE_LENGTH_CM / 2 else "near")
            for b in bounces
            if rally["serve"] - 0.01 <= b["time"] <= rally["end"]
        ]
        server = serving_side(strikes, landed)
        unseen = bool(server) and SERVE_FLIGHT <= strikes[0][0] - landed[0][0] < 1.5
        if unseen:
            # The ball had already bounced: the serve itself went unseen.
            strikes.insert(0, (max(0, landed[0][0] - 0.2), *strikes[0][1:3], server))
        for order, (time, x, y, side) in enumerate(strikes):
            person = player_at(poses, times, along, time, x, y, side)
            found.append(
                dict(
                    time=round(time, 3),
                    rally=index,
                    side=side,
                    serve=order == 0 and abs(time - rally["serve"]) < 1.2,
                    # A serve bounces first on the side of whoever serves.
                    confirmed=bool(landed) and landed[0][1] == side,
                    ball=(x, y),
                    seen=order > 0 or not unseen,
                    size=person[2] if person else None,
                    joints=person[1] if person else None,
                )
            )
    return found


def my_sides(path, found, rallies, references, initial):
    """End of the table where the user plays in each rally, from how both players look."""
    marks = []
    for video, time, box in references:
        frame, _ = read_frame(video, time)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        sig = signature_from_box(frame, (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)))
        if sig:
            marks.append(sig)
    count = len(rallies)
    leads = [0.0] * count
    if marks:
        cap = cv2.VideoCapture(str(path))
        try:
            for index in range(count):
                scores = {}
                for stroke in found:
                    if stroke["rally"] != index or not stroke["joints"]:
                        continue
                    if len(scores.setdefault(stroke["side"], [])) >= 2:
                        continue
                    cap.set(cv2.CAP_PROP_POS_MSEC, stroke["time"] * 1000)
                    ok, frame = cap.read()
                    value = looks(frame, stroke["joints"], marks) if ok else None
                    if value is not None:
                        scores[stroke["side"]].append(value)
                if scores.get("near") and scores.get("far"):
                    leads[index] = float(np.mean(scores["near"]) - np.mean(scores["far"]))
        finally:
            cap.release()
    if any(leads):
        return steady(centred(leads), rallies)
    return swapped(path, found, rallies, initial)


def swapped(path, found, rallies, initial):
    """The same without any mark of the user: only that they start at the ``initial`` end.

    When the players change ends, both ends change of look at once. Each end is only compared
    with itself, so that light and distance do not matter.
    """
    count = len(rallies)
    seen = {"near": {}, "far": {}}
    cap = cv2.VideoCapture(str(path))
    try:
        for stroke in found:
            looked = seen[stroke["side"]].setdefault(stroke["rally"], [])
            if not stroke["joints"] or len(looked) >= 4:
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, stroke["time"] * 1000)
            ok, frame = cap.read()
            sig = look(frame, stroke["joints"]) if ok else None
            if sig:
                looked.append(sig.stripes)
    finally:
        cap.release()
    alike = np.zeros((count, count))
    for ends in seen.values():
        known = [i for i, looked in ends.items() if looked]
        if len(known) < 8:
            continue
        rows = np.array([np.sqrt(np.mean(ends[i], axis=0)).ravel() for i in known])
        rows -= rows.mean(axis=0)
        alike[np.ix_(known, known)] += rows @ rows.T / max(np.trace(rows @ rows.T), 1e-9)
    if not alike.any():
        return [initial] * count
    leads = np.linalg.eigh(alike)[1][:, -1]
    ends = steady(leads.tolist(), rallies)
    here = np.array(ends) == ends[0]
    if min(here.sum(), (~here).sum()) < 4:
        return [initial] * count
    gap = abs(leads[here].mean() - leads[~here].mean())
    spread = np.sqrt((leads[here].var() * here.sum() + leads[~here].var() * (~here).sum()) / count)
    if gap < APART * spread:
        return [initial] * count  # nobody changed ends
    return [initial if same else ("far" if initial == "near" else "near") for same in here]


def centred(leads):
    """Remove the bias of the camera, which makes one end always look more like the user."""
    seen = np.array([v for v in leads if v])
    if len(seen) < 8:
        return leads
    low, high = seen.min(), seen.max()
    for _ in range(20):
        upper = seen > (low + high) / 2
        if upper.all() or not upper.any():
            return leads
        low, high = seen[~upper].mean(), seen[upper].mean()
    spread = np.sqrt(
        (seen[~upper].var() * (~upper).sum() + seen[upper].var() * upper.sum()) / len(seen)
    )
    # Without two clear groups the user may have stayed at the same end all along.
    if min(upper.sum(), (~upper).sum()) < 4 or high - low < 4 * spread:
        return leads
    middle = (low + high) / 2
    return [v and float(v - middle) for v in leads]


def steady(leads, rallies):
    """Most likely end per rally. Changing ends is cheap after a break, dear between points."""
    unit = float(np.mean([abs(v) for v in leads if v]))
    ways = {"near": (0.0, []), "far": (0.0, [])}
    for index, lead in enumerate(leads):
        pause = rallies[index]["serve"] - rallies[index - 1]["end"] if index else BREAK
        price = unit * (1 if pause >= BREAK else 6)
        reached = {}
        for side, sign in (("near", 1), ("far", -1)):
            other = "far" if side == "near" else "near"
            score, past = max(
                ways[side], (ways[other][0] - price, ways[other][1]), key=lambda w: w[0]
            )
            reached[side] = (score + sign * lead, [*past, side])
        ways = reached
    return max(ways.values(), key=lambda w: w[0])[1]


def in_turn(found, rallies, sides, turns):
    """Make the serves agree with the order of service where it is known."""
    result = []
    for index, turn in enumerate(turns):
        played = [s for s in found if s["rally"] == index]
        if turn is None or not played:
            result += played
            continue
        side = sides[index] if turn else ("far" if sides[index] == "near" else "near")
        first = played[0]
        if first["side"] != side:
            follows = len(played) > 1 and played[1]["side"] == side
            # Nothing can be returned before the ball has bounced, nor right before a serve.
            false_start = follows and (
                played[1]["time"] < rallies[index]["serve"]
                or played[1]["time"] - first["time"] < RETURN_MIN
            )
            if false_start or not first["seen"]:
                played = played[1:]
        if not played or played[0]["side"] != side:
            after = (played or [first])[0]
            time = round(max(0, after["time"] - RETURN), 3)
            hidden = dict(time=time, side=side, seen=False, joints=None, size=None)
            played = [after | hidden, *played]
        serve, *rest = played
        result.append(serve | dict(serve=True, confirmed=True))
        result += [s | dict(serve=False) for s in rest]
    return result


def classify(found, poses, sides, hand):
    """Final strokes: whose they are and forehand, backhand or serve."""
    times = [p["time"] for p in poses]
    result = []
    for stroke in found:
        mine = sides[stroke["rally"]] == stroke["side"]
        racket = hand if mine else "right"  # the rival's hand is unknown
        margin = None
        if stroke["joints"]:
            around = gesture.track(poses, times, stroke["joints"], stroke["time"])
            values = gesture.features(around, stroke["ball"], stroke["side"], racket)
            margin = None if values is None else gesture.forehand(values) - 0.5
        if stroke["serve"]:
            kind = "serve"
        elif margin is None:
            kind = None
        else:
            kind = "forehand" if margin > 0 else "backhand"
        result.append(
            dict(
                time=stroke["time"],
                rally=stroke["rally"],
                mine=mine,
                side=stroke["side"],
                # False when it was worked out from the return instead of being seen.
                seen=stroke["seen"],
                head=above(stroke["joints"]) if stroke["joints"] and stroke["seen"] else None,
                kind=kind,
                sure=stroke["confirmed"]
                if stroke["serve"]
                else margin is not None and abs(margin) > SURE,
            )
        )
    return result


def derive(path, data, corners, hand, references, initial):
    """Everything that can be worked out again from a stored analysis within seconds."""
    corners, bounces = straighten(corners, data["bounces"], data["rallies"])
    found = detect(path_of(data["trail"]), data["poses"], corners, data["rallies"], bounces)
    sides = my_sides(path, found, data["rallies"], references, initial)
    guesses = [None] * len(sides)
    for stroke in found:
        if stroke["serve"]:
            guesses[stroke["rally"]] = stroke["side"] == sides[stroke["rally"]]
    turns = servers(data["rallies"], sides, data["scores"], guesses)
    strokes = classify(in_turn(found, data["rallies"], sides, turns), data["poses"], sides, hand)
    return dict(bounces=bounces, strokes=strokes, sides=sides)
