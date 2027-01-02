"""Bodies of the players in 3D for the rallies prepared by ``tt_data.pipeline.scenes``.

Runs in the environment made by ``scripts/install_bodies.py``, not in that of the application:

    data/tools/bodies/venv/bin/python workers/bodies.py data/tools/bodies <match>/scenes 3,4,5

The model gives a body for each frame, but it trembles and floats. So a skeleton of constant
size is then fitted to the whole rally, with the joints of the model, the ones seen in the
image, feet that rest on the floor and do not slide, and a racket that meets the ball when and
where the ball changes direction. Units: metres, in the coordinates of the camera.
"""

import base64
import json
import logging
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from _device import batch_size, empty_cache, torch_device
from contact import join
from torch.nn import functional as F

FLOOR = -0.76
CROP = 768
BATCH = 6
SAMPLES = 32  # frames used to work out the size of each player
OUT_OF_REACH = 0.7  # metres from the wrist, as seen by the model, to the ball
ARM = 0.2  # metres from the wrist to a ball that is being hit
SPIN = 0.25  # radians the spin of the ball may hide of the direction of the racket
TABLE = (1.525, 2.74)  # metres
GIRTH = 0.1  # metres from the middle of a leg, or of the hips, to the edge of the table
LEGS = [f"{name}.{side}" for side in "LR" for name in ("upperleg01", "lowerleg01", "foot")]
PULL = 0.6  # of the strokes on the place of the body, against the image
WRIST = 0.6  # cosine of the largest angle between the hand and the forearm
SIDES = ("near", "far")
MOVING = ["root", "spine05", "spine03", "spine01", "neck01", "head"] + [
    f"{name}.{side}"
    for side in "LR"
    for name in (
        "upperleg01",
        "lowerleg01",
        "foot",
        "clavicle",
        "upperarm01",
        "lowerarm01",
        "wrist",
    )
]
# Joints of the 2D detector (COCO) and how precise they are, relative to a wrist.
JOINTS = {
    5: ("upperarm01.L", 2),
    6: ("upperarm01.R", 2),
    7: ("lowerarm01.L", 1),
    8: ("lowerarm01.R", 1),
    9: ("wrist.L", 1),
    10: ("wrist.R", 1),
    11: ("upperleg01.L", 2.2),
    12: ("upperleg01.R", 2.2),
    13: ("lowerleg01.L", 1),
    14: ("lowerleg01.R", 1),
    15: ("foot.L", 1),
    16: ("foot.R", 1),
}


def fit_device_for(infer_dev):
    """Keep tiny-tensor Adam fitting on CPU when using MPS; keep CUDA/CPU unified."""
    return "cpu" if infer_dev == "mps" else infer_dev


START = time.monotonic()
infer_device = torch_device()
device = fit_device_for(infer_device)


def tensor(x, dev=None):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=device if dev is None else dev)


def rotations(x):
    """Rotation matrices from their first two columns."""
    a = F.normalize(x[..., :3], dim=-1)
    b = x[..., 3:]
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def columns(m):
    return torch.cat([m[..., :, 0], m[..., :, 1]], -1)


def smooth(x, sigma):
    """Gaussian filter along the first axis."""
    reach = int(4 * sigma) + 1
    kernel = torch.exp(-0.5 * (torch.arange(-reach, reach + 1, device=device) / sigma) ** 2)
    rows = x.reshape(len(x), -1).T[:, None]
    rows = F.pad(rows, (reach, reach), mode="replicate")
    return F.conv1d(rows, (kernel / kernel.sum())[None, None])[:, 0].T.reshape(x.shape)


def robust(x, limit):
    """Quadratic for small values and linear for large ones."""
    return (torch.sqrt(1 + (x / limit) ** 2) - 1) * 2 * limit * limit


class Lens:
    """The camera of the match, as worked out in ``tt_data.pipeline.space``."""

    def __init__(self, camera, width, height):
        self.rotation = tensor(camera["rotation"])
        self.move = tensor(camera["translation"]) / 100
        self.focal, self.bend = float(camera["focal"]), float(camera["bend"])
        self.centre = tensor(camera["centre"])
        self.width, self.height = width, height

    def world(self, points):
        return (points - self.move) @ self.rotation

    def camera(self, points):
        return points @ self.rotation.T + self.move

    def pixels(self, points):
        """Where they would be seen without the curvature of the lens."""
        return points[..., :2] / points[..., 2:].clamp(min=0.1) * self.focal + self.centre

    def crop(self, frame, centre, reach):
        """Square cut of a frame, without the curvature, and the camera that sees it."""
        dev = frame.device
        centre_t = tensor(centre, dev)
        lens_centre = self.centre.to(dev)
        steps = (torch.arange(CROP, device=dev) + 0.5) / CROP * 2 - 1
        grid = torch.stack(torch.meshgrid(steps, steps, indexing="xy"), -1) * reach
        flat = (grid + centre_t - lens_centre) / self.focal
        flat = flat * (1 + self.bend * (flat**2).sum(-1, keepdim=True).clamp(max=1))
        spot = flat * self.focal + lens_centre + 0.5
        grid = spot / tensor([self.width, self.height], dev) * 2 - 1
        cut = F.grid_sample(frame[None], grid[None], mode="bicubic", align_corners=False)
        zoom = CROP / 2 / reach
        shift = (lens_centre - centre_t) * zoom + CROP / 2
        matrix = torch.eye(3, device=dev)
        matrix[0, 0] = matrix[1, 1] = self.focal * zoom
        matrix[:2, 2] = shift
        return cut[0].clamp(0, 1), matrix


class Model:
    """Multi-HMR 2, told which camera is looking instead of having to guess it."""

    def __init__(self, home):
        load = torch.hub.load
        # The backbone comes from the copy installed, without asking the network.
        torch.hub.load = lambda _repo, name, **options: load(
            str(home / "dinov3"), name, source="local", **options
        )
        sys.path.insert(0, str(home / "multi-hmr2" / "src"))
        logging.disable(logging.WARNING)
        from multihmr2 import InferenceSession

        try:
            self.net = InferenceSession(str(home / "multihmr2.pt"), device=infer_device).model
        finally:
            torch.hub.load = load
        empty_cache()
        self.body = self.net.full_body_decoder.body_model
        if infer_device == "mps":
            # Anny's default warp_lbs skinning is CPU/CUDA-only and rejects MPS tensors.
            self.net.full_body_decoder.lowres_body_model.set_skinning_method("lbs")
        self.names = list(self.body.bone_labels)
        self.parents = [int(p) for p in self.body.bone_parents]
        encode = self.net.encoder.forward
        self.camera = None

        def forward(x):
            seen = encode(x)
            seen.K = self.camera.to(seen.K)
            return seen

        self.net.encoder.forward = forward
        self.mean = tensor([0.485, 0.456, 0.406], infer_device)[:, None, None]
        self.spread = tensor([0.229, 0.224, 0.225], infer_device)[:, None, None]

    def look(self, crops, cameras):
        self.camera = torch.stack(cameras)
        images = (torch.stack(crops) - self.mean) / self.spread
        fast = torch.amp.autocast("cuda") if infer_device == "cuda" else nullcontext()
        with torch.inference_mode(), fast:
            found = self.net(images, conf_thresh=0.3, lowres=True)
        return [f.persons for f in found]

    def rest(self, shape):
        """Body with that shape in its resting pose."""
        shape = shape.to(infer_device)
        still = torch.eye(4, device=infer_device).repeat(1, len(self.names), 1, 1)
        labels = self.body.phenotype_labels
        with torch.no_grad():
            made = self.body(
                pose_parameters=still,
                phenotype_kwargs={k: shape[None, i] for i, k in enumerate(labels)},
                local_changes_kwargs={
                    k: torch.zeros(1, device=infer_device) for k in self.body.local_change_labels
                },
            )
        faces = self.body.faces.cpu().numpy()
        if faces.shape[1] == 4:
            faces = np.r_[faces[:, :3], faces[:, [0, 2, 3]]]
        return dict(
            joints=made["rest_bone_poses"][0, :, :3, 3].float().cpu().numpy().astype(float),
            vertices=made["rest_vertices"][0].float().cpu().numpy().astype(float),
            weights=self.body.vertex_bone_weights.cpu().numpy().astype(float),
            bones=self.body.vertex_bone_indices.cpu().numpy().astype(int),
            faces=faces.astype(int),
        )


def around(people, time, side, lens):
    """Centre and half size, in pixels, of the part of the image where a player is."""
    close = [p for p in people if abs(p["time"] - time) < 0.35]
    if not close:
        close = [min(people, key=lambda p: abs(p["time"] - time))]
    boxes = []
    for person in close:
        seen = np.array([j for j in person["joints"] if j is not None])
        boxes.append([*seen.min(axis=0), *seen.max(axis=0)])
    x0, y0, x1, y1 = np.median(boxes, axis=0)
    # The players at the far end are half hidden by the table, but their size is known.
    ends = tensor([[0.76, 3.0 if side == "near" else -0.6, 0.0]])
    usual = 1.1 * lens.focal / float(lens.camera(ends)[0, 2])
    if side == "far":
        return ((x0 + x1) / 2, y0 + 0.75 * usual), usual
    return ((x0 + x1) / 2, (y0 + y1) / 2), max(0.85 * max(x1 - x0, y1 - y0), 0.5 * usual)


def closest(persons, joints, lens, names, reach):
    """Which of the bodies found is the player, given the joints seen in the image."""
    if persons.num_person == 0:
        return None
    known = [i for i in JOINTS if joints[i] is not None]
    if not known:
        return None
    bones = [names.index(JOINTS[i][0]) for i in known]
    seen = lens.pixels(persons.j3d.float()[:, bones].to(device))
    gaps = torch.linalg.norm(seen - tensor([joints[i] for i in known]), dim=-1).median(1).values
    best = int(gaps.argmin())
    return best if float(gaps[best]) < 0.2 * reach else None


def watch(model, lens, plan, wanted):
    """Run the model on some frames: ``wanted`` is a sorted list of (frame, side, people).

    Returns {(frame, side): (joints, turns, shape)}.
    """
    result, waiting = {}, []

    def empty():
        if not waiting:
            return
        found = model.look([w[1] for w in waiting], [w[2] for w in waiting])
        for (key, _, _, joints, reach), persons in zip(waiting, found, strict=True):
            best = closest(persons, joints, lens, model.names, reach)
            if best is None:
                continue
            posed = persons.bone_poses[best, :, :3, :3].float()
            rest = persons.rest_bone_poses[best, :, :3, :3].float()
            turns = posed @ rest.transpose(-1, -2)
            result[key] = tuple(
                x.cpu() for x in (persons.j3d[best].float(), turns, persons.shape[best].float())
            )
        waiting.clear()

    video = cv2.VideoCapture(plan["video"])
    limit = batch_size(BATCH, mps=4)
    place, picture = -1, None
    for number, side, people in wanted:
        if number != place:
            if not 0 < number - place < 40:
                video.set(cv2.CAP_PROP_POS_FRAMES, number)
                place = number - 1
            while place < number:
                ok = video.grab()
                place += 1
            ok, frame = video.retrieve() if ok else (False, None)
            if not ok:
                continue
            picture = (
                torch.from_numpy(frame).to(infer_device).flip(-1).permute(2, 0, 1).float() / 255
            )
        time = number / plan["fps"]
        centre, reach = around(people, time, side, lens)
        cut, matrix = lens.crop(picture, centre, reach)
        joints = min(people, key=lambda p: abs(p["time"] - time))["joints"]
        waiting.append(((number, side), cut, matrix, joints, reach))
        if len(waiting) == limit:
            empty()
    empty()
    video.release()
    empty_cache()
    return result


def turn(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class Body:
    """A player reduced to the bones that matter, with the racket in a closed hand."""

    def __init__(self, model, shape, turns, hand):
        """``turns``: rotation of all the bones in several frames; ``hand``: L or R."""
        self.names, self.hand = model.names, hand
        rest = model.rest(shape)
        self.index = index = {name: i for i, name in enumerate(self.names)}
        self.free = [i for i, name in enumerate(self.names) if name in MOVING]
        self.slot = {self.names[i]: k for k, i in enumerate(self.free)}
        joints, parents = rest["joints"], model.parents
        local = torch.stack(
            [
                turns[:, i] if p < 0 else turns[:, p].transpose(-1, -2) @ turns[:, i]
                for i, p in enumerate(parents)
            ],
            1,
        )
        fixed = rotations(columns(local).median(0).values).cpu().numpy().astype(float)
        # Racket: halfway between the way of the hand and that of the thumb, facing the palm.
        wrist = index[f"wrist.{hand}"]
        ahead = joints[index[f"finger3-1.{hand}"]] - joints[wrist]
        ahead /= np.linalg.norm(ahead)
        knuckles = [joints[index[f"finger{finger}-1.{hand}"]] for finger in (2, 5)]
        thumb = knuckles[0] - knuckles[1]
        thumb -= (thumb @ ahead) * ahead
        thumb /= np.linalg.norm(thumb)
        palm = np.cross(ahead, thumb)
        if palm @ (joints[index["spine03"]] - joints[wrist]) < 0:
            palm = -palm
        for finger in (2, 3, 4, 5):
            grip = 0.55 if finger == 2 else 1  # the index finger rests on the rubber
            for part, angle in ((1, 60), (2, 75), (3, 45)):
                bend = turn(np.cross(ahead, palm), np.radians(angle * grip))
                fixed[index[f"finger{finger}-{part}.{hand}"]] = bend
            fixed[index[f"metacarpal{finger - 1}.{hand}"]] = np.eye(3)
        self.blade = 0.125 * ahead + 0.1 * thumb
        axis = self.blade / np.linalg.norm(self.blade)
        normal = palm - (palm @ axis) * axis
        # Resting pose with the lesser bones already in place.
        n = len(self.names)
        turned, placed, owner = np.empty((n, 3, 3)), np.empty((n, 3)), np.empty(n, int)
        for i, p in enumerate(parents):
            own = np.eye(3) if i in self.free else fixed[i]
            if p < 0:
                turned[i], placed[i] = own, joints[i]
            else:
                turned[i] = turned[p] @ own
                placed[i] = placed[p] + turned[p] @ (joints[i] - joints[p])
            owner[i] = self.free.index(i) if i in self.free else owner[p]
        self.turned = turned[self.free]
        elbow = index[f"lowerarm01.{hand}"]
        self.ahead = turned[wrist] @ ahead
        self.forearm = placed[wrist] - placed[elbow]
        self.forearm /= np.linalg.norm(self.forearm)
        self.elbow = self.free.index(elbow)
        # In this pose, the racket is seen from the wrist like this.
        k = self.free.index(wrist)
        self.wrist = k
        self.blade = self.turned[k] @ self.blade
        self.normal = self.turned[k] @ (normal / np.linalg.norm(normal))
        self.grip = self.turned[k] @ (0.075 * ahead + 0.012 * palm)
        self.parents = [-1 if parents[i] < 0 else int(owner[parents[i]]) for i in self.free]
        self.placed = placed[self.free]
        self.offsets = np.array(
            [self.placed[k] - (self.placed[p] if p >= 0 else 0) for k, p in enumerate(self.parents)]
        )
        chain = np.eye(len(self.free))
        for k, p in enumerate(self.parents):
            if p >= 0:
                chain[k] += chain[p]
        chain[:, 0] = 0  # the root is already in its place
        self.chain, self.reach = tensor(chain), tensor(self.offsets)
        self.origin = [max(p, 0) for p in self.parents]
        self._skin(rest, turned, placed, owner)
        self.scale, self.shift = 1.0, np.zeros(3)
        self.soles = []
        for side in "LR":
            k = self.slot[f"foot.{side}"]
            mine = np.flatnonzero(self.shares[:, k] > 0.6)
            mine = mine[:: max(1, len(mine) // 150)]
            self.soles.append((k, tensor(self.vertices[mine] - self.placed[k])))

    def _skin(self, rest, turned, placed, owner):
        used = np.unique(rest["faces"])
        new = np.full(len(rest["vertices"]), -1)
        new[used] = np.arange(len(used))
        self.faces = new[rest["faces"]]
        self.bare = rest["vertices"][used]
        self.rest_joints = rest["joints"]
        bones, weights = rest["bones"][used], rest["weights"][used]
        moved = np.einsum(
            "vkij,vkj->vki", turned[bones], self.bare[:, None] - rest["joints"][bones]
        )
        self.vertices = np.einsum("vk,vki->vi", weights, moved + placed[bones])
        self.shares = np.zeros((len(used), len(self.free)))
        np.add.at(self.shares, (np.arange(len(used))[:, None], owner[bones]), weights)

    def pose(self, turns, root):
        """Position of the bones: ``turns`` are measured from the resting pose."""
        # Every bone is where its ancestors take it, all added up at once.
        steps = torch.einsum("tkij,kj->tki", turns[:, self.origin], self.reach) * self.scale
        return root[:, None] + torch.einsum("kn,tni->tki", self.chain, steps)

    def clothes(self):
        """0 skin, 1 shirt, 2 shorts, 3 shoe, 4 hair and 5 sock."""
        joints, index, bare = self.rest_joints, self.index, self.bare
        main = self.shares.argmax(1)
        names = np.array([self.names[self.free[k]] for k in main])
        plain = np.array([name.split(".")[0] for name in names])
        left = np.char.endswith(names, ".L")
        height = bare[:, 2]

        def share(a, b):
            """How far along the limb, from 0 to 1."""
            result = np.empty(len(bare))
            for side, mask in (("L", left), ("R", ~left)):
                start = joints[index[f"{a}.{side}"]]
                way = joints[index[f"{b}.{side}"]] - start
                result[mask] = (bare[mask] - start) @ way / (way @ way)
            return result

        kinds = np.zeros(len(bare), np.uint8)
        trunk = np.isin(plain, ["spine05", "spine03", "spine01", "clavicle"])
        kinds[trunk] = 1
        kinds[(plain == "upperarm01") & (share("upperarm01", "lowerarm01") < 0.55)] = 1
        thigh = plain == "upperleg01"
        kinds[thigh & (share("upperleg01", "lowerleg01") < 0.72)] = 2
        waist = joints[index["upperleg01.L"]][2] + 0.04
        middle = trunk | (plain == "root") | (thigh & (height > waist - 0.12))
        kinds[middle] = np.where(height[middle] > waist, 1, 2)
        collar = height > joints[index["neck01"]][2] + 0.015
        kinds[(kinds == 1) & collar & np.isin(plain, ["spine01", "spine03"])] = 0
        kinds[plain == "foot"] = 3
        kinds[(plain == "lowerleg01") & (height < joints[index["foot.L"]][2] + 0.05)] = 5
        head = plain == "head"
        base = joints[index["head"]]
        toes = bare[plain == "foot"][:, 1].mean() - joints[index["foot.L"]][1]
        front = (bare[:, 1] - base[1]) * np.sign(toes)
        up = (height - base[2]) / (height[head].max() - base[2])
        hair = (up > 0.78) | ((up > 0.5) & (front < 0.055)) | ((up > 0.2) & (front < 0))
        kinds[head & hair] = 4
        return kinds

    def _dress(self, kinds):
        """Clothes are loose: smoother than the skin and a little apart from it."""
        v = self.vertices.copy()
        edges = np.r_[self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]]
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        count = np.maximum(np.bincount(edges.ravel(), minlength=len(v)), 1)[:, None]
        for worn, rounds, gap in (((1, 2), 25, 0.012), ((3,), 12, 0.006)):
            mask = np.isin(kinds, worn)
            for _ in range(rounds):
                total = np.zeros_like(v)
                np.add.at(total, edges[:, 0], v[edges[:, 1]])
                np.add.at(total, edges[:, 1], v[edges[:, 0]])
                v[mask] = 0.5 * v[mask] + 0.5 * (total / count)[mask]
            a, b, c = (v[self.faces[:, i]] for i in range(3))
            flat = np.cross(b - a, c - a)
            out = np.zeros_like(v)
            for i in range(3):
                np.add.at(out, self.faces[:, i], flat)
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
            v[mask] += gap * out[mask]
        return v

    def export(self):
        """What the viewer needs, in centimetres."""
        size = self.scale * 100
        kinds = self.clothes()
        v = self._dress(kinds)
        low, span = v.min(0), float(np.ptp(v, 0).max())
        main = np.argsort(-self.shares, 1)[:, :4]
        weights = np.take_along_axis(self.shares, main, 1)
        weights = np.round(weights / weights.sum(1, keepdims=True) * 255).astype(int)
        weights[:, 0] += 255 - weights.sum(1)

        def pack(values, kind):
            return base64.b64encode(values.astype(kind).tobytes()).decode()

        return dict(
            vertices=pack(np.round((v - low) / span * 65535), "<u2"),
            origin=(low * size).round(3).tolist(),
            size=span * size,
            faces=pack(self.faces, "<u2"),
            bones=pack(main, "u1"),
            weights=pack(weights, "u1"),
            cloth=pack(kinds, "u1"),
            parents=self.parents,
            offsets=(self.offsets * size).round(3).tolist(),
            hand=self.wrist,
            head=self.slot["head"],
            racket=dict(
                at=((self.blade + self.shift) * size).round(2).tolist(),
                grip=(self.grip * size).round(2).tolist(),
                normal=self.normal.round(4).tolist(),
            ),
        )


def hits_of(rally, side):
    """Strokes of a player: time, place, direction of the racket and how much to trust them."""
    checks = rally["checks"]
    result = []
    for i, node in enumerate(rally["nodes"]):
        if node["kind"] != "hit" or node["side"] != side:
            continue
        clear = [checks[k] == "seen" for k in (i - 1, i) if 0 <= k < len(checks)]
        face = node["face"]
        result.append(
            dict(
                time=node["time"],
                at=np.array(node["at"]) / 100,
                trust=1.0 if any(clear) else 0.3,
                face=np.array(face) if face else np.array([0, 1.0, 0]),
                sure=(1.0 if all(clear) else 0.25) if face else 0.0,
            )
        )
    return result


def within(points, side):
    """How far inside the table are the legs, in metres, to the end of the player or aside."""
    end = points[..., 1] if side == "far" else TABLE[1] - points[..., 1]
    aside = torch.minimum(points[..., 0], TABLE[0] - points[..., 0])
    # Players leave the table backwards, unless they are already almost out by the side.
    return torch.relu(torch.minimum(end + GIRTH, 4 * (aside + GIRTH)))


def settle(
    body, lens, side, turned, root, dots, clear, bones, dot_at, between, strokes=None, rounds=300
):
    """Put a body where it matches the image with the feet on the floor.

    The model is wrong about the distance when the camera is far, up to more than a metre, and
    the table often hides the feet. The posture is not touched, only the place. The strokes tell
    the distance: the hand was where the ball was. ``strokes``: when, where and how sure.
    """
    legs = [body.slot[name] for name in LEGS]
    with torch.no_grad():
        flat = body.pose(turned, torch.zeros_like(root))
        soles = torch.cat(
            [sole @ turned[:, k].mT * body.scale + flat[:, k, None] for k, sole in body.soles], 1
        )
    root = root.clone().requires_grad_()
    optimiser = torch.optim.Adam([root], lr=0.03)
    for step in range(rounds):
        spots = flat + root[:, None]
        miss = torch.linalg.norm(lens.pixels(between(spots[:, bones], dot_at)) - dots, dim=-1)
        loss = (robust(miss / lens.width * 1920 / 15, 12.0) * clear).mean()
        low = lens.world(soles + root[:, None])[..., 2].min(1).values - FLOOR
        loss = loss + robust(low / 0.1, 3.0).mean()
        loss = loss + (within(lens.world(spots[:, legs]), side) / 0.1).pow(2).mean()
        loss = loss + ((root[2:] - 2 * root[1:-1] + root[:-2]) / 0.02).pow(2).mean() * 0.2
        if strokes:
            hit_at, ball, trust = strokes
            apart = torch.linalg.norm(
                between(lens.world(spots[:, body.wrist]), hit_at) - ball, dim=-1
            )
            loss = loss + (robust(torch.relu(apart - ARM) / 0.1, 2.0) * trust).mean() * PULL
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step == int(rounds * 0.7):
            optimiser.param_groups[0]["lr"] = 0.006
    return root.detach()


def fit(body, lens, side, times, joints, turns, known, people, hits, fps=None, rounds=1200):
    """Adjust the poses of the model to everything that is known.

    ``known`` tells in which frames the model saw the player. Without ``fps`` the frames are
    unrelated, and the size of the body and the place of the racket are worked out too.
    """
    count, slot = len(times), body.slot
    target = turns[:, body.free] @ tensor(body.turned).transpose(-1, -2)
    seen = tensor(known)
    moving = fps is not None
    x = columns(target)
    root = joints[:, 0]
    if moving:
        x, root = smooth(x, 1.5), smooth(root, 4.0)
    x, root = x.clone(), root.clone()

    def place(when):
        """Frame before each instant and what is left to it, to interpolate."""
        when = np.asarray(when)
        if not moving:
            near = np.abs(times[None] - when[:, None]).argmin(1)
            return torch.tensor(near, device=device), torch.zeros(len(when), device=device)
        at = np.clip((when - times[0]) * fps, 0, count - 1.001)
        return torch.tensor(at.astype(int), device=device), tensor(at - at.astype(int))

    def between(values, spot):
        i, part = spot
        if not moving:
            return values[i]
        part = part.reshape(-1, *[1] * (values.dim() - 1))
        return values[i] * (1 - part) + values[i + 1] * part

    # Joints seen in the image.
    reach = 0.5 / fps if moving else 0.05
    people = [p for p in people if times[0] - reach <= p["time"] <= times[-1] + reach]
    if not moving:
        people = [p for p in people if np.abs(times - p["time"]).min() < 0.05]
    order = list(JOINTS)
    bones = [slot[JOINTS[i][0]] for i in order]
    blank = [0.0, 0.0]
    dots = tensor([[p["joints"][i] or blank for i in order] for p in people]).reshape(-1, 12, 2)
    clear = tensor([[p["joints"][i] is not None for i in order] for p in people]).reshape(-1, 12)
    if side == "far":  # hidden by the table
        clear = clear * tensor([1] * 6 + [0.3] * 2 + [0.02] * 4)
    blur = tensor([JOINTS[i][1] for i in order]) * (13 if side == "near" else 5)
    blur = blur * lens.width / 1920
    dot_at = place([p["time"] for p in people]) if people else None

    hits = [h for h in hits if times[0] - reach <= h["time"] <= times[-1] + reach]
    if moving and people:
        strokes = hits and (
            place([h["time"] for h in hits]),
            tensor([h["at"] for h in hits]),
            tensor([h["trust"] for h in hits]),
        )
        root = settle(
            body, lens, side, rotations(x), root, dots, clear, bones, dot_at, between, strokes
        )
    x, root = x.requires_grad_(), root.requires_grad_()
    groups = [dict(params=[x], lr=0.01), dict(params=[root], lr=0.006)]
    grow = torch.zeros(1, device=device, requires_grad=not moving)
    shift = tensor(body.shift).requires_grad_(not moving)
    if not moving:
        groups += [dict(params=[grow], lr=0.002), dict(params=[shift], lr=0.001)]

    offered = len(hits)
    if hits:
        # A ball out of reach was misplaced: going for it would twist the body.
        wrist = joints[:, body.index[f"wrist.{body.hand}"]]
        if moving:
            wrist = wrist - joints[:, 0] + root.detach()
        wrist = lens.world(wrist)
        apart = torch.linalg.norm(
            between(wrist, place([h["time"] for h in hits])) - tensor([h["at"] for h in hits]),
            dim=-1,
        )
        hits = [h for h, gap in zip(hits, apart.tolist(), strict=True) if gap < OUT_OF_REACH]
    if hits:
        hit_at = place([h["time"] for h in hits])
        ball = tensor([h["at"] for h in hits])
        face = tensor([h["face"] for h in hits])
        trust, sure = tensor([h["trust"] for h in hits]), tensor([h["sure"] for h in hits])

    legs = [slot[name] for name in LEGS]
    arm = [slot[f"{name}.{body.hand}"] for name in ("upperarm01", "lowerarm01", "wrist")]
    # The arm of the racket is the fastest: it is allowed sharper movements.
    ease, loose = torch.ones(len(body.free), device=device), torch.ones(1, device=device)
    ease[arm[1:]], loose = 0.3, torch.ones(len(body.free), device=device)
    loose[arm] = 0.12
    ease = torch.cat([ease, tensor([0.3])])[:, None]
    blade, normal = tensor(body.blade), tensor(body.normal)
    ahead, forearm = tensor(body.ahead), tensor(body.forearm)
    upright = [tensor(body.turned[k][:, 2]) for k, _ in body.soles]
    optimiser = torch.optim.Adam(groups)
    base = body.scale
    for step in range(rounds):
        body.scale = base * torch.exp(grow)
        turned = rotations(x)
        spots = body.pose(turned, root)
        hand = turned[:, body.wrist]
        racket = spots[:, body.wrist] + body.scale * (hand @ (blade + shift))
        world = lens.world(torch.cat([spots, racket[:, None]], 1))
        gap = torch.linalg.matrix_norm(turned - target)
        loss = (robust(gap, 0.25) * seen[:, None]).mean() * 30
        if people:
            spot = lens.pixels(between(spots[:, bones], dot_at))
            miss = torch.linalg.norm(spot - dots, dim=-1) / blur
            loss = loss + (robust(miss, 1.5) * clear).mean()
        if moving:
            pull = (world[2:] - 2 * world[1:-1] + world[:-2]) * fps**2 * ease
            loss = loss + robust(pull / 40, 1.0).mean() * 2.5
            loss = loss + robust((pull[1:] - pull[:-1]) / 15, 1.0).mean() * 1.5
            curl = ((turned[2:] - 2 * turned[1:-1] + turned[:-2]) ** 2).sum((-1, -2))
            loss = loss + (curl * loose).mean() * 120 * (fps / 30) ** 4
            depth = (root[2:] - 2 * root[1:-1] + root[:-2])[:, 2] * fps**2
            loss = loss + ((depth / 4) ** 2).mean() * 0.3
        else:
            loss = loss + ((root - joints[:, 0]) ** 2).mean() * 0.5
        ground = 0
        for (k, sole), up in zip(body.soles, upright, strict=True):
            points = lens.world(
                sole @ turned[:, k].transpose(-1, -2) * body.scale + spots[:, k, None]
            )
            height = points[..., 2] - FLOOR
            low = height.min(1).values
            ground = ground + (torch.relu(-height) / 0.01).pow(2).mean() * 0.5
            ground = ground + robust(low / 0.03, 1.0).mean() * 0.6
            if moving:
                middle = points.mean(1)
                speed = torch.linalg.norm(middle[1:] - middle[:-1], dim=-1) * fps
                touch = torch.exp(-low[1:].detach().clamp(min=0) / 0.03)
                slide = speed**2 / (speed**2 + 0.35**2)
                ground = ground + (touch * slide).mean() * 4
                still = torch.exp(-((speed.detach() / 0.6) ** 2))
                level = ((turned[:, k] @ up) @ lens.rotation)[1:, 2]
                ground = ground + (still * torch.relu(1 - level - 0.012)).mean() * 60
        loss = loss + ground * (1 if side == "near" else 0.7)
        # A wrist does not bend much more than this.
        bent = ((hand @ ahead) * (turned[:, body.elbow] @ forearm)).sum(-1)
        loss = loss + (torch.relu(WRIST - bent) ** 2).mean() * 60
        # Neither the legs nor the racket go through the table.
        loss = loss + (within(world[:, legs], side) / 0.05).pow(2).mean() * 3
        r = world[:, -1]
        inside = ((r[:, 0] > 0) & (r[:, 0] < 1.525) & (r[:, 1] > 0) & (r[:, 1] < 2.74)).float()
        loss = loss + (inside * (torch.relu(0.08 - r[:, 2]) / 0.03) ** 2).mean() * 2
        if hits:
            apart = torch.linalg.norm(between(world[:, -1], hit_at) - ball, dim=-1)
            loss = loss + (robust(apart / 0.03, 2.0) * trust).mean() * 0.8
            # Either face may hit, so the sign does not matter.
            aim = F.normalize(between(lens.world(hand @ normal + lens.move), hit_at), dim=-1)
            angle = torch.sqrt(2 * (1 - (aim * face).sum(-1).abs()).clamp(min=0) + 1e-6)
            angle = torch.relu(angle - SPIN)
            loss = loss + (robust(angle / 0.35, 1.0) * sure).mean() * 0.8
        if not moving:
            loss = loss + (grow / 0.05).pow(2).sum() * 0.5 + (shift / 0.03).pow(2).sum() * 0.3
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if step == int(rounds * 0.7):
            for group in optimiser.param_groups:
                group["lr"] *= 0.2
    with torch.no_grad():
        body.scale = float(base * torch.exp(grow))
        body.shift = shift.detach().cpu().numpy().astype(float)
        turned = rotations(x)
        spots = body.pose(turned, root)
        report = {}
        if hits:
            hand = turned[:, body.wrist]
            racket = lens.world(spots[:, body.wrist] + body.scale * (hand @ (blade + shift)))
            apart = torch.linalg.norm(between(racket, hit_at) - ball, dim=-1)
            aim = F.normalize(between(lens.world(hand @ normal + lens.move), hit_at), dim=-1)
            angle = torch.rad2deg(torch.arccos((aim * face).sum(-1).abs().clamp(max=1)))
            report["hits"] = f"{len(hits)}/{offered}"
            report["ball_cm"] = (apart * 100).round(decimals=1).tolist()
            report["face_deg"] = angle.round().tolist()
            bent = ((hand @ ahead) * (turned[:, body.elbow] @ forearm)).sum(-1)
            bent = torch.rad2deg(torch.arccos(bent.clamp(-1, 1)))
            report["wrist_deg"] = between(bent, hit_at).round().tolist()
            apart = turned[:, arm].transpose(-1, -2) @ target[:, arm]
            apart = (torch.einsum("tkii->tk", apart) - 1) / 2
            apart = torch.rad2deg(torch.arccos(apart.clamp(-1, 1)))
            report["moved_deg"] = between(apart, hit_at).median(0).values.round().tolist()
        if people:
            spot = lens.pixels(between(spots[:, bones], dot_at))
            miss = torch.linalg.norm(spot - dots, dim=-1)[clear > 0.5]
            report["table_cm"] = round(float(within(lens.world(spots[:, legs]), side).max()) * 100)
            report["pixels"] = round(float(miss.median()), 1) if len(miss) else None
    return turned, spots[:, 0], report


def quaternions(m):
    """Rotations as x, y, z, w."""
    k = np.empty((*m.shape[:-2], 4, 4))
    k[..., 0, 0] = m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2]
    k[..., 1, 1] = m[..., 1, 1] - m[..., 0, 0] - m[..., 2, 2]
    k[..., 2, 2] = m[..., 2, 2] - m[..., 0, 0] - m[..., 1, 1]
    k[..., 3, 3] = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    for i, j, value in (
        (0, 1, m[..., 1, 0] + m[..., 0, 1]),
        (0, 2, m[..., 2, 0] + m[..., 0, 2]),
        (1, 2, m[..., 2, 1] + m[..., 1, 2]),
        (0, 3, m[..., 2, 1] - m[..., 1, 2]),
        (1, 3, m[..., 0, 2] - m[..., 2, 0]),
        (2, 3, m[..., 1, 0] - m[..., 0, 1]),
    ):
        k[..., i, j] = k[..., j, i] = value
    q = np.linalg.eigh(k / 3)[1][..., -1]
    for i in range(1, len(q)):  # the shortest way from one frame to the next
        q[i] *= np.where((q[i] * q[i - 1]).sum(-1) < 0, -1, 1)[:, None]
    return q


def movement(body, lens, turned, root):
    """Turns of every bone from its parent, for a world with y upwards."""
    swap = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.0]])
    way = swap @ lens.rotation.cpu().numpy().astype(float).T
    turned = turned.cpu().numpy().astype(float)
    local = np.stack(
        [
            way @ turned[:, k] if p < 0 else turned[:, p].transpose(0, 2, 1) @ turned[:, k]
            for k, p in enumerate(body.parents)
        ],
        1,
    )
    place = lens.world(root).cpu().numpy() * 100 @ swap
    return dict(
        root=place.round(2).tolist(),
        turns=quaternions(local).reshape(len(local), -1).round(4).tolist(),
    )


def write(file, value):
    draft = file.with_suffix(".tmp")
    draft.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
    draft.replace(file)


def side_of(rally, who):
    return rally["me"] if who == "me" else SIDES[rally["me"] == "near"]


def meet(model, lens, plan, who):
    """Work out the size of a player, and how the racket is held, from some of the strokes."""
    moments = []
    for rally in plan["rallies"]:
        side = side_of(rally, who)
        for hit in hits_of(rally, side):
            if hit["trust"] == 1:
                number = min(rally["frames"], key=lambda n: abs(n / plan["fps"] - hit["time"]))
                good = side == "near", rally["quality"] == "good"
                moments.append((good, number, side, rally["people"][side], hit))
    # Better from close by, and spread over the match.
    near = [m for m in moments if m[0][0]]
    chosen = near if len(near) >= 12 else moments
    chosen = sorted(chosen, key=lambda m: m[1])
    chosen = [chosen[i] for i in np.unique(np.linspace(0, len(chosen) - 1, SAMPLES).astype(int))]
    found = watch(model, lens, plan, [(n, side, people) for _, n, side, people, _ in chosen])
    chosen = [m for m in chosen if (m[1], m[2]) in found]
    if len(chosen) < 5:
        raise RuntimeError("No se ve bien a los jugadores")
    joints, turns, shapes = (
        torch.stack([found[m[1], m[2]][i] for m in chosen]).to(device) for i in range(3)
    )
    ball = torch.stack([tensor(m[4]["at"]) for m in chosen])
    votes = {}
    for hand in "LR":
        wrist = lens.pixels(joints[:, model.names.index(f"wrist.{hand}")])
        votes[hand] = torch.linalg.norm(wrist - lens.pixels(lens.camera(ball)), dim=-1)
    left = int((votes["L"] < votes["R"]).sum())
    if who == "me":
        hand = "L" if plan["hand"] == "left" else "R"
    else:
        hand = "L" if left > 0.65 * len(chosen) else "R"
    body = Body(model, shapes.median(0).values, turns, hand)
    side = chosen[0][2] if len({m[2] for m in chosen}) == 1 else "near"
    times = np.array([m[1] / plan["fps"] for m in chosen])
    people = [p for m in chosen for p in m[3] if abs(p["time"] - m[1] / plan["fps"]) < 0.05]
    *_, report = fit(
        body,
        lens,
        side,
        times,
        joints,
        turns,
        np.ones(len(chosen)),
        people,
        [m[4] for m in chosen],
        rounds=700,
    )
    tall = float(np.ptp(body.vertices[:, 2])) * body.scale
    print(
        f"# {who}: {len(chosen)} frames, left {left}, hand {hand}, height {tall:.2f} m, "
        f"scale {body.scale:.3f}, shift {body.shift.round(3)}, {report}",
        file=sys.stderr,
        flush=True,
    )
    return body


def clock():
    return round(time.monotonic() - START)


def rebuild(model, lens, plan, rally, bodies, shapes):
    """A whole rally, or None if the players cannot be followed.

    Between rallies a player may leave the image: then there is no movement for that one.
    """
    calm = not rally["nodes"]
    frames, fps = rally["frames"], rally["scene"]["fps"]
    times = np.array(frames) / plan["fps"]
    spotted = {s: np.array([p["time"] for p in rally["people"][s]]) for s in SIDES}
    wanted = [
        (n, side, rally["people"][side])
        for n, time in zip(frames, times, strict=True)
        for side in SIDES
        if len(spotted[side]) and np.abs(spotted[side] - time).min() < 0.25
    ]
    found = watch(model, lens, plan, wanted)
    print(f"# {clock()} s, {len(found)} poses", file=sys.stderr, flush=True)
    players = {}
    for side in SIDES:
        known = np.array([(n, side) in found for n in frames])
        if known.mean() < 0.4 and not calm:
            return None
        if known.sum() < 5 or len(frames) < 10:
            players[side] = None
            continue
        where = np.flatnonzero(known)
        source = [frames[where[np.abs(where - i).argmin()]] for i in range(len(frames))]
        joints, turns = (
            torch.stack([found[n, side][i] for n in source]).to(device) for i in range(2)
        )
        body = bodies["me" if side == rally["me"] else "rival"]
        turned, root, report = fit(
            body,
            lens,
            side,
            times,
            joints,
            turns,
            known,
            rally["people"][side],
            hits_of(rally, side),
            fps,
            rounds=600 if calm else 1200,
        )
        players[side] = movement(body, lens, turned, root)
        print(
            f"# {clock()} s, {rally['rally']} {side} {known.mean():.2f} {report}",
            file=sys.stderr,
            flush=True,
        )
    scene = rally["scene"] | dict(players=players)
    if not calm:
        gaps = join(scene, shapes)
        print(f"# {rally['rally']} from racket to ball, cm: {gaps}", file=sys.stderr, flush=True)
    return scene


def main():
    home, folder = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    wanted = [int(n) for n in sys.argv[3].split(",")]
    torch.manual_seed(0)
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    lens = Lens(plan["camera"], plan["width"], plan["height"])
    model = Model(home)
    kept = folder / "bodies.pt"
    if kept.exists():
        bodies = torch.load(kept, weights_only=False, map_location=device)
    else:
        bodies = {who: meet(model, lens, plan, who) for who in ("me", "rival")}
        write(folder / "bodies.json", {who: body.export() for who, body in bodies.items()})
        draft = kept.with_suffix(".tmp")
        torch.save(bodies, draft)
        draft.replace(kept)
    shapes = json.loads((folder / "bodies.json").read_text(encoding="utf-8"))
    gaps = json.loads((folder / "gaps.json").read_text(encoding="utf-8"))
    known = {r["rally"]: r for r in plan["rallies"] + gaps["rallies"]}
    rallies = [known[n] for n in wanted]
    for done, rally in enumerate(rallies):
        print(f"{done / len(rallies):.3f}", flush=True)
        scene = rebuild(model, lens, plan, rally, bodies, shapes)
        if scene:
            write(folder / f"{rally['rally']}.json", scene)
        else:
            (folder / f"{rally['rally']}.skip").touch()


if __name__ == "__main__":
    main()
