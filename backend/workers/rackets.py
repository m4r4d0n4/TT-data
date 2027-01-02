"""Turn the arms of the finished rallies so that the rackets are where the video shows them.

    python rackets.py <folder of the racket model> <folder scenes of a match> <rallies>

Runs in the environment of the bodies. The body model does not see the racket: it only knows
the hand. Here the racket is looked for in each frame and the wrist and, less, the forearm are
turned as little as possible to match it, smoothly. The tilt of the blade hardly changes: it
comes from the ball. The file ``<rally>.racket`` tells that a rally is done.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from _device import batch_size, empty_cache
from contact import arm_of, join
from contact import turns_to_matrices as turns_to_matrices

AROUND = 75.0  # cm looked at to each side of the expected place
SURE = 0.5  # of the detector
AWAY = 45.0  # cm from the expected place from which it is another racket
FAR = 30.0  # cm from there from which a sighting is worth little
CLOSE = 25.0  # cm between the racket and the ball for the stroke to be respected
BLADE, LENGTH = 7.6, 16.0  # cm from the centre of the blade to its edge and to the end
BATCH = 16
ELBOW = 0.35  # radians that the forearm may turn
DRIFT = 2.5  # cm that remain unexplained


def matrices_to_turns(m):
    """As x, y, z, w, each one close to the one before."""
    result = []
    for r in m:
        k = np.empty((4, 4))
        k[:3, :3] = r + r.T - np.trace(r) * np.eye(3)
        k[3, :3] = k[:3, 3] = r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]
        k[3, 3] = np.trace(r)
        q = np.linalg.eigh(k)[1][:, -1]
        result.append(-q if result and q @ result[-1] < 0 else q)
    return np.array(result)


class Lens:
    """The camera of the plan, for a world with y upwards."""

    def __init__(self, seen):
        swap = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.0]])
        self.rotation = np.array(seen["rotation"]) @ swap
        self.translation, self.centre = np.array(seen["translation"]), np.array(seen["centre"])
        self.focal, self.bend = seen["focal"], seen["bend"]

    def project(self, points):
        """Pixels, and pixels in a centimetre at that distance. Arrays or tensors."""
        rotation, translation, centre = self.rotation, self.translation, self.centre
        if isinstance(points, torch.Tensor):
            rotation, translation, centre = map(torch.tensor, (rotation, translation, centre))
        p = points @ rotation.T + translation
        flat = p[..., :2] / p[..., 2:]
        flat = flat * (1 + self.bend * (flat**2).sum(-1).clip(max=1)[..., None])
        return flat * self.focal + centre, self.focal / p[..., 2]


def rotation(turn):
    """Matrices of rotation vectors."""
    x, y, z = turn.unbind(-1)
    none = torch.zeros_like(x)
    cross = torch.stack([none, -z, y, z, none, -x, -y, x, none], -1).reshape(*x.shape, 3, 3)
    return torch.linalg.matrix_exp(cross)


def match(lens, arm, racket, frames, seen, sure, touches=()):
    """Directions of the hand and the forearm for the racket to be seen at ``seen``.

    ``seen`` are the tip, the neck and the end of the handle in pixels, for ``frames``. In
    ``touches``, (frame, place of the ball), the racket has to stay as close to it as it was.
    """
    spot, way, elbow, fore, _ = arm
    place, grip, normal = (np.array(racket[k]) for k in ("at", "grip", "normal"))
    axis = (place - grip) / np.linalg.norm(place - grip)
    marks = np.stack([place + axis * BLADE, place - axis * BLADE, place - axis * LENGTH])
    spot, way, elbow, fore, marks, frame, place = (
        torch.tensor(x) for x in (spot, way, elbow, fore, marks, np.stack([axis, normal]), place)
    )
    frames, seen, sure = (torch.tensor(np.asarray(x)) for x in (frames, seen, sure))
    axis, normal = way @ frame[0], way @ frame[1]
    other = torch.linalg.cross(axis, normal)
    basis = torch.stack([axis, normal, other], -1)
    # In radians: around the blade it is free; its tilt, much less.
    loose = torch.tensor([0.25, 0.9, 0.35], dtype=torch.float64)
    x = torch.zeros(len(spot), 3, dtype=torch.float64, requires_grad=True)
    bent = torch.zeros(len(spot), 3, dtype=torch.float64, requires_grad=True)
    # What is left is not known: the place of the elbow, the detector.
    drift = torch.zeros(len(spot), 2, dtype=torch.float64, requires_grad=True)
    share = sure[:, None] * torch.tensor([1.0, 1.0, 0.5], dtype=torch.float64)
    solver = torch.optim.LBFGS([x, bent, drift], max_iter=150, line_search_fn="strong_wolfe")

    hits = torch.tensor([k for k, _ in touches], dtype=torch.long)
    balls = torch.tensor(np.array([b for _, b in touches], dtype=float).reshape(-1, 3))
    apart = spot[hits] + way[hits] @ place - balls
    near = torch.linalg.norm(apart, dim=-1) < CLOSE
    hits, balls, apart = hits[near], balls[near], apart[near]

    def turned():
        bend = rotation(bent * ELBOW)
        hand = rotation((basis @ (x * loose)[..., None])[..., 0]) @ way
        # The hand goes with the forearm.
        return bend @ hand, bend @ fore, elbow + (bend @ (spot - elbow)[..., None])[..., 0]

    def cost():
        solver.zero_grad()
        hand, _, wrist = turned()
        points = wrist[:, None] + marks @ hand.transpose(1, 2)
        dots, size = lens.project(points)
        gap = (dots[frames] - seen) / size[frames][..., None] - drift[frames][:, None] * DRIFT
        far = (gap**2).sum(-1) / 2.5**2
        total = (share * 6 * torch.log1p(far / 6)).sum()
        total = total + 0.5 * (x**2).sum() + (bent**2).sum() + (drift**2).sum()
        moved = wrist[hits] + hand[hits] @ place - balls - apart
        total = total + (moved**2).sum() / 3.0**2
        for value, soft in ((x, 0.25), (bent, 0.25), (drift, 0.3)):
            total = total + ((value[1:] - value[:-1]) ** 2).sum() / soft**2 * 0.2
            bends = value[2:] - 2 * value[1:-1] + value[:-2]
            total = total + (bends**2).sum() / soft**2
        total.backward()
        return total

    solver.step(cost)
    with torch.no_grad():
        hand, fore, _ = turned()
        return hand.numpy(), fore.numpy()


def pick(found, corner, spot, size):
    """The racket expected at ``spot`` among those found, or None."""
    best = None
    for score, points, _ in found:
        points = points + corner
        away = np.linalg.norm(points[:2].mean(axis=0) - spot) / size
        long = np.linalg.norm(points[0] - points[2]) / size
        value = score - away / 100
        if score > SURE and away < AWAY and long < 36 and (best is None or value > best[0]):
            best = value, score, points[:3]
    return best


def steady(found, spot, size):
    """The sightings that follow one another without jumps: the rest are something else."""
    if not found:
        return []
    frames = np.array([i for i, *_ in found])
    away = np.array([p[:2].mean(axis=0) - spot[i] for i, _, p in found]) / size[frames, None]
    worth = np.array([score for _, score, _ in found]) - (np.linalg.norm(away, axis=1) / FAR) ** 2
    totals, origins = worth.copy(), np.full(len(found), -1)
    for j in range(1, len(found)):
        since = slice(max(0, j - 60), j)
        jump = np.linalg.norm(away[since] - away[j], axis=1) - 4 * (frames[j] - frames[since])
        paths = totals[since] - np.maximum(0, jump) / 10
        if paths.max() > 0:
            origins[j] = since.start + paths.argmax()
            totals[j] += paths.max()
    j, kept = int(totals.argmax()), []
    while j >= 0:
        kept.append(found[j])
        j = origins[j]
    return kept[::-1]


def look(net, video, frames, players, lens):
    """Rackets of both players in the frames of a rally: side -> (frame, score, points)."""
    result, waiting = {side: [] for side in players}, []

    def flush():
        for (side, i, corner, spot, size), found in zip(
            waiting, net([w[-1] for w in crops]), strict=True
        ):
            best = pick(found, corner, spot, size)
            if best:
                result[side].append((i, *best[1:]))
        waiting.clear()
        crops.clear()

    crops = []
    limit = batch_size(BATCH, mps=8)
    video.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    now = frames[0]
    for i, wanted in enumerate(frames):
        while now < wanted:
            video.grab()
            now += 1
        ok, image = video.read()
        now += 1
        if not ok:
            break
        height, width = image.shape[:2]
        for side, (spot, size) in players.items():
            reach = int(min(2 * AROUND * size[i], height))
            corner = np.clip(spot[i] - reach / 2, 0, [width - reach, height - reach]).astype(int)
            if not (np.abs(spot[i] - corner - reach / 2) < reach / 2).all():
                continue
            x, y = corner
            waiting.append((side, i, corner, spot[i], size[i]))
            crops.append((image[y : y + reach, x : x + reach],))
        if len(crops) >= limit:
            flush()
    if crops:
        flush()
    return result


def touches_of(scene, side, count):
    """Frames in which that player hits the ball, and where the ball is."""
    result = []
    for event in scene["events"]:
        k = round((event["time"] - scene["start"]) * scene["fps"])
        if event["kind"] == "hit" and event["side"] == side and 0 <= k < count:
            x, y, z = event["at"]
            result.append((k, (x, z, y)))
    return result


def rebuild(net, folder, plan, bodies, rally):
    """Correct one rally."""
    file = folder / f"{rally['rally']}.json"
    scene = json.loads(file.read_text(encoding="utf-8"))
    if "racket" in scene:
        return  # it was stopped just before leaving the mark
    lens, hands, expected = Lens(plan["camera"]), {}, {}
    for side, movement in scene["players"].items():
        if movement:
            body = bodies["me" if side == rally["me"] else "rival"]
            arm = arm_of(body, movement)
            hands[side], (spot, way, *_) = (body, arm), arm
            expected[side] = lens.project(spot + way @ np.array(body["racket"]["at"]))
    video = cv2.VideoCapture(plan["video"])
    seen = look(net, video, rally["frames"], expected, lens)
    video.release()
    share = {}
    for side, (body, arm) in hands.items():
        count = len(arm[0])
        found = steady(seen[side], *expected[side])
        share[side] = round(len(found) / count, 2)
        if len(found) < 4:
            continue
        frames, sure, points = zip(*found, strict=True)
        touches = touches_of(scene, side, count)
        hand, fore = match(lens, arm, body["racket"], frames, np.stack(points), sure, touches)
        turns = np.array(scene["players"][side]["turns"]).reshape(count, -1, 4)
        fixed, upper = body["hand"], arm[4]
        turns[:, fixed] = matrices_to_turns(fore.transpose(0, 2, 1) @ hand)
        turns[:, body["parents"][fixed]] = matrices_to_turns(upper.transpose(0, 2, 1) @ fore)
        scene["players"][side]["turns"] = turns.reshape(count, -1).round(4).tolist()
    join(scene, bodies)
    scene["racket"] = dict(seen=share)
    draft = file.with_suffix(".tmp")
    draft.write_text(json.dumps(scene, separators=(",", ":")), encoding="utf-8")
    draft.replace(file)


def main(home, folder, wanted):
    from racket_net import Rackets

    folder = Path(folder)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    bodies = json.loads((folder / "bodies.json").read_text(encoding="utf-8"))
    rallies = {r["rally"]: r for r in plan["rallies"]}
    net = Rackets(Path(home))
    for i, number in enumerate(wanted):
        rebuild(net, folder, plan, bodies, rallies[number])
        empty_cache()
        (folder / f"{number}.racket").touch()
        print(f"{(i + 1) / len(wanted):.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(n) for n in sys.argv[3].split(",")])
