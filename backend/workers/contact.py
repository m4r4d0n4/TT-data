"""Make the ball meet the racket in every stroke of a finished rally.

The place of the ball far from the camera, and that of the racket, are only known to a few
centimetres: what is left of the gap when the body has been fitted is given to the ball. Its
flight bends a little, more the closer to the stroke, and the bounces do not move.
"""

import numpy as np

LIMIT = 40.0  # cm: from here on something else is wrong, and moving the ball would hide it
HALF = 2.8  # cm from the middle of the blade to that of a ball touching it
TABLE = (152.5, 274.0)
RADIUS = 2.0


def turns_to_matrices(q):
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=float), -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def arm_of(body, movement):
    """In every frame, place and direction of the hand, the same of the forearm, and
    direction of the arm."""
    root = np.array(movement["root"])
    local = turns_to_matrices(np.array(movement["turns"]).reshape(len(root), -1, 4))
    ways, spots = [], []
    for i, (parent, offset) in enumerate(zip(body["parents"], body["offsets"], strict=True)):
        if parent < 0:
            ways.append(local[:, i])
            spots.append(root)
        else:
            ways.append(ways[parent] @ local[:, i])
            spots.append(spots[parent] + ways[parent] @ np.array(offset))
    hand = body["hand"]
    fore = body["parents"][hand]
    return spots[hand], ways[hand], spots[fore], ways[fore], ways[body["parents"][fore]]


def blade_of(body, movement, position):
    """Middle and normal of the racket at a position, in frames, with z upwards."""
    spot, way, *_ = arm_of(body, movement)
    i = min(int(position), len(spot) - 2)
    share = position - i
    at, normal = (np.array(body["racket"][k]) for k in ("at", "normal"))
    places, normals = spot[i : i + 2] + way[i : i + 2] @ at, way[i : i + 2] @ normal
    place = places[0] * (1 - share) + places[1] * share
    normal = normals[0] * (1 - share) + normals[1] * share
    return place[[0, 2, 1]], normal[[0, 2, 1]] / np.linalg.norm(normal)


def join(scene, bodies):
    """Move the ball of ``scene``, in place. Returns the gaps there were, in cm."""
    events, fps, count = scene["events"], scene["fps"], len(scene["ball"])
    moves, gaps = np.zeros((len(events), 3)), []
    for i, event in enumerate(events):
        position = (event["time"] - scene["start"]) * fps
        movement = event["kind"] == "hit" and scene["players"].get(event["side"])
        if not movement or not 0 <= position <= count - 1 or count < 2:
            continue
        body = bodies["me" if event["side"] == scene["me"] else "rival"]
        place, normal = blade_of(body, movement, position)
        # The ball is on the side of the blade that looks at the other player.
        ahead = -1 if event["side"] == "near" else 1
        place = place + normal * (HALF if normal[1] * ahead >= 0 else -HALF)
        move = place - np.array(event["at"])
        gaps.append(round(float(np.linalg.norm(move)), 1))
        if gaps[-1] <= LIMIT:
            moves[i] = move
            event["at"] = np.round(place, 1).tolist()
    if not moves.any():
        return gaps
    times = np.array([e["time"] for e in events])
    now = scene["start"] + np.arange(count) / fps
    bend = np.stack([np.interp(now, times, moves[:, k]) for k in range(3)], 1)
    for i, spot in enumerate(scene["ball"]):
        if spot is None or not bend[i].any():
            continue
        x, y, z = np.array(spot) + bend[i]
        if spot[2] >= RADIUS - 0.5 and 0 <= x <= TABLE[0] and 0 <= y <= TABLE[1]:
            z = max(z, RADIUS)
        scene["ball"][i] = [round(float(v), 1) for v in (x, y, z)]
    return gaps
