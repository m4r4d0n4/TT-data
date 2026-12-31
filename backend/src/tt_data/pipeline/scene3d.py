"""Cinematic 3D Bullet-Time transition renderer (pure NumPy + OpenCV, zero extra deps).

Takes a match's stored 3D ``scenes/<rally>.json`` and ``bodies.json`` (or falls back to
table + 3D ball trajectory) and renders a smooth Matrix-style camera orbit starting and
ending at the exact real video camera pose so the transition morphs seamlessly out of
and back into real 1080p footage.
"""

from __future__ import annotations

import base64
import json
import math
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 152.5
LENGTH = 274.0
NET = 15.25
FLOOR = -76.0
CENTER = np.array([WIDTH * 0.5, 16.0, LENGTH * 0.5], dtype=np.float32)

# Default timing for one 3D Bullet-Time moment inside a climax rally.
MORPH_IN_SEC = 0.42
ORBIT_SEC = 2.25
MORPH_OUT_SEC = 0.42
SLOW_MO_RATE = 0.14  # advances ~0.32 s of real rally flight across the 2.25 s orbit

_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)

SHIRT_ME_RGB = (22, 160, 133)
SHIRT_RIVAL_RGB = (224, 109, 56)
_CLOTH_BASE_RGB = (
    (57, 68, 86), SHIRT_ME_RGB, (30, 36, 46),
    (216, 226, 236), (39, 47, 60), (216, 226, 236),
)


@dataclass(frozen=True)
class BodyMesh:
    """Decoded skinned player mesh ready for fast vectorized LBS pose evaluation."""

    vertices: np.ndarray        # (V, 3) float32 rest pose in Three.js (X, Y_up, Z) cm
    faces: np.ndarray           # (F, 3) int32 triangle indices
    bones: np.ndarray           # (V, 4) int32 bone indices
    weights: np.ndarray         # (V, 4) float32 normalized weights
    face_bgr: np.ndarray        # (F, 3) float32 base BGR color per triangle [0..255]
    parents: tuple[int, ...]
    offsets: np.ndarray         # (B, 3) float32 bone local offsets
    inv_bind_pos: np.ndarray    # (B, 3) float32 negative bind world positions
    root_bone: int
    hand_bone: int
    racket_verts: np.ndarray    # (RV, 3) float32 local hand-space racket mesh
    racket_faces: np.ndarray    # (RF, 3) int32
    racket_bgr: np.ndarray      # (RF, 3) float32


@dataclass(frozen=True)
class BulletTimePlan:
    """Exact timing & 3D scene data for a rally's cinematic 3D Bullet-Time transition."""

    rally_index: int
    t_enter: float              # absolute video time where morph-in starts
    t_resume: float             # absolute video time where real video resumes after orbit
    scene: dict
    bodies: dict[str, BodyMesh] | None
    orbit_deg: float = 118.0
    style: str = "players"         # "ball" (clean Hawk-Eye ball-only) or "players"
    camera_mode: str = "orbit"  # "orbit" (3/4 orbit) or "follow" (ball-tracking close-up)


def _vec(p: list[float] | tuple[float, float, float]) -> np.ndarray:
    """Convert match world (x, y, z_up) cm to Three.js render coords (x, z_up, y)."""
    return np.array([float(p[0]), float(p[2]), float(p[1])], dtype=np.float32)


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _build_cylinder(
    center: np.ndarray,
    axis: np.ndarray,
    radius: float,
    height: float,
    segments: int,
    bgr: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a closed 3D cylinder mesh aligned with ``axis`` centered at ``center``."""
    u = _norm(axis.astype(np.float32))
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(u, ref))) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    t1 = _norm(np.cross(u, ref))
    t2 = np.cross(u, t1)

    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False, dtype=np.float32)
    ring = (
        np.cos(angles)[:, None] * t1[None, :] + np.sin(angles)[:, None] * t2[None, :]
    ) * radius
    half = u * (height * 0.5)
    top_c = center + half
    bot_c = center - half
    verts = np.vstack([top_c[None, :], bot_c[None, :], top_c + ring, bot_c + ring]).astype(
        np.float32
    )
    faces: list[tuple[int, int, int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        ti, tj = 2 + i, 2 + j
        bi, bj = 2 + segments + i, 2 + segments + j
        faces.append((0, ti, tj))
        faces.append((1, bj, bi))
        faces.append((ti, bi, bj))
        faces.append((ti, bj, tj))
    f_arr = np.asarray(faces, dtype=np.int32)
    c_arr = np.tile(np.asarray(bgr, dtype=np.float32), (len(f_arr), 1))
    return verts, f_arr, c_arr


def _build_box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    bgr: tuple[float, float, float],
    subdiv_xz: tuple[int, int] = (1, 1),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 3D box mesh (with optional top-face grid subdivision for clean perspective)."""
    cx, cy, cz = center
    sx, sy, sz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    nx, nz = subdiv_xz

    verts: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []

    # Subdivided top face (Y = cy + sy) for rock-solid near-plane clipping & shading
    xs = np.linspace(cx - sx, cx + sx, nx + 1)
    zs = np.linspace(cz - sz, cz + sz, nz + 1)
    base_top = len(verts)
    for iz in range(nz + 1):
        for ix in range(nx + 1):
            verts.append([float(xs[ix]), float(cy + sy), float(zs[iz])])
    for iz in range(nz):
        for ix in range(nx):
            i0 = base_top + iz * (nx + 1) + ix
            i1 = i0 + 1
            i2 = i0 + (nx + 1)
            i3 = i2 + 1
            faces.append((i0, i2, i3))
            faces.append((i0, i3, i1))

    # Remaining 5 faces of the box
    b = len(verts)
    corners = [
        [cx - sx, cy - sy, cz - sz],
        [cx + sx, cy - sy, cz - sz],
        [cx + sx, cy - sy, cz + sz],
        [cx - sx, cy - sy, cz + sz],
        [cx - sx, cy + sy, cz - sz],
        [cx + sx, cy + sy, cz - sz],
        [cx + sx, cy + sy, cz + sz],
        [cx - sx, cy + sy, cz + sz],
    ]
    verts.extend(corners)
    side_quads = (
        (0, 1, 2, 3),  # bottom
        (0, 4, 5, 1),  # far (-Z)
        (2, 6, 7, 3),  # near (+Z)
        (0, 3, 7, 4),  # left (-X)
        (1, 5, 6, 2),  # right (+X)
    )
    for a, b0, c, d in side_quads:
        faces.append((b + a, b + b0, b + c))
        faces.append((b + a, b + c, b + d))

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    c_arr = np.tile(np.asarray(bgr, dtype=np.float32), (len(f_arr), 1))
    return v_arr, f_arr, c_arr


def decode_body(raw: dict, shirt_rgb: tuple[int, int, int]) -> BodyMesh:
    """Decode one player entry from ``scenes/bodies.json`` into ready-to-skin arrays."""
    packed = np.frombuffer(base64.b64decode(raw["vertices"]), dtype=np.uint16).reshape(-1, 3)
    origin = np.asarray(raw["origin"], dtype=np.float32)
    verts = packed.astype(np.float32) * (float(raw["size"]) / 65535.0) + origin
    faces = np.frombuffer(base64.b64decode(raw["faces"]), dtype=np.uint16).reshape(-1, 3).astype(
        np.int32
    )
    bones = np.frombuffer(base64.b64decode(raw["bones"]), dtype=np.uint8).reshape(-1, 4).astype(
        np.int32
    )
    w_raw = np.frombuffer(base64.b64decode(raw["weights"]), dtype=np.uint8).reshape(-1, 4)
    weights = w_raw.astype(np.float32) / 255.0
    w_sum = weights.sum(axis=1, keepdims=True)
    weights = np.where(w_sum > 1e-6, weights / np.maximum(w_sum, 1e-6), weights)

    cloth = np.frombuffer(base64.b64decode(raw["cloth"]), dtype=np.uint8)
    palette = list(_CLOTH_BASE_RGB)
    palette[1] = shirt_rgb
    pal_bgr = np.asarray([(b, g, r) for (r, g, b) in palette], dtype=np.float32)
    vert_bgr = pal_bgr[np.clip(cloth, 0, len(pal_bgr) - 1)]
    face_bgr = vert_bgr[faces].mean(axis=1)

    parents = tuple(int(p) for p in raw["parents"])
    offsets = np.asarray(raw["offsets"], dtype=np.float32)
    n_bones = len(parents)
    bind_pos = np.zeros((n_bones, 3), dtype=np.float32)
    root_bone = 0
    for i, p in enumerate(parents):
        if p < 0:
            root_bone = i
            bind_pos[i] = offsets[i]
        else:
            bind_pos[i] = bind_pos[p] + offsets[i]

    # Build 3D racket in hand-bone local space (red + black rubber blades + wooden handle)
    rk = raw["racket"]
    centre = np.asarray(rk["at"], dtype=np.float32)
    grip = np.asarray(rk["grip"], dtype=np.float32)
    normal = _norm(np.asarray(rk["normal"], dtype=np.float32))
    v1, f1, c1 = _build_cylinder(centre + normal * 0.45, normal, 7.6, 0.9, 14, (56, 47, 201))
    v2, f2, c2 = _build_cylinder(centre - normal * 0.45, normal, 7.6, 0.9, 14, (28, 24, 21))
    way = centre - grip
    h_len = float(np.linalg.norm(way)) + 3.0
    v3, f3, c3 = _build_cylinder(grip + way * 0.4, way, 1.4, h_len, 8, (85, 138, 185))
    rk_verts = np.vstack([v1, v2, v3])
    rk_faces = np.vstack([f1, f2 + len(v1), f3 + len(v1) + len(v2)])
    rk_bgr = np.vstack([c1, c2, c3])

    return BodyMesh(
        vertices=verts,
        faces=faces,
        bones=bones,
        weights=weights,
        face_bgr=face_bgr,
        parents=parents,
        offsets=offsets,
        inv_bind_pos=-bind_pos,
        root_bone=root_bone,
        hand_bone=int(raw["hand"]),
        racket_verts=rk_verts,
        racket_faces=rk_faces,
        racket_bgr=rk_bgr,
    )


def load_bodies(scenes_dir: Path) -> dict[str, BodyMesh] | None:
    """Load decoded ``me`` and ``rival`` 3D bodies from ``scenes/bodies.json`` if available."""
    path = scenes_dir / "bodies.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "me" not in raw or "rival" not in raw:
            return None
        return {
            "me": decode_body(raw["me"], SHIRT_ME_RGB),
            "rival": decode_body(raw["rival"], SHIRT_RIVAL_RGB),
        }
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def load_scene(scenes_dir: Path, rally_index: int) -> dict | None:
    """Load one rally's 3D scene JSON (or ball-only fallback from ``plan.json``)."""
    from tt_data.pipeline import scenes as scenes_mod

    def _valid(candidate: dict | None) -> bool:
        return bool(
            isinstance(candidate, dict)
            and candidate.get("camera")
            and candidate.get("ball")
            and candidate.get("start") is not None
            and candidate.get("end") is not None
        )

    path = scenes_dir / f"{rally_index}.json"
    sc: dict | None = None
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if _valid(raw):
                sc = raw
        except (OSError, ValueError, TypeError):
            sc = None
    if sc is None:
        fallback = scenes_mod.ball_scene(scenes_dir, rally_index)
        if _valid(fallback):
            sc = fallback
    return sc


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert quaternion array ``(..., 4)`` in ``[x, y, z, w]`` order to 3x3 rotation matrices."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    n = np.where(n > 1e-8, n, 1.0)
    x, y, z, w = x / n, y / n, z / n, w / n
    m = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    m[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    m[..., 0, 1] = 2.0 * (x * y - z * w)
    m[..., 0, 2] = 2.0 * (x * z + y * w)
    m[..., 1, 0] = 2.0 * (x * y + z * w)
    m[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    m[..., 1, 2] = 2.0 * (y * z - x * w)
    m[..., 2, 0] = 2.0 * (x * z - y * w)
    m[..., 2, 1] = 2.0 * (y * z + x * w)
    m[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return m


def skin_body(
    body: BodyMesh, movement: dict, frame_pos: float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate posed 3D body vertices and 3D racket vertices at fractional frame ``frame_pos``."""
    roots = movement["root"]
    turns = movement["turns"]
    n_frames = len(roots)
    i = max(0, min(n_frames - 1, int(math.floor(frame_pos))))
    k = min(n_frames - 1, i + 1)
    frac = max(0.0, min(1.0, frame_pos - i))

    n_bones = len(body.parents)
    q0 = np.asarray(turns[i], dtype=np.float32).reshape(n_bones, 4)
    q1 = np.asarray(turns[k], dtype=np.float32).reshape(n_bones, 4)
    dots = (q0 * q1).sum(axis=1, keepdims=True)
    q1 = np.where(dots < 0.0, -q1, q1)
    q = (1.0 - frac) * q0 + frac * q1
    rots = _quat_to_mat(q)

    root_pos = (1.0 - frac) * np.asarray(roots[i], dtype=np.float32) + frac * np.asarray(
        roots[k], dtype=np.float32
    )

    world_r = np.empty((n_bones, 3, 3), dtype=np.float32)
    world_t = np.empty((n_bones, 3), dtype=np.float32)
    for b, p in enumerate(body.parents):
        if p < 0:
            world_r[b] = rots[b]
            world_t[b] = root_pos
        else:
            world_r[b] = world_r[p] @ rots[b]
            world_t[b] = world_r[p] @ body.offsets[b] + world_t[p]

    # Skin transform: skin_R = world_R, skin_t = world_R @ inv_bind_pos + world_t
    skin_t = np.einsum("bij,bj->bi", world_r, body.inv_bind_pos) + world_t

    # Vectorized 4-bone linear blend skinning (V, 3)
    v = body.vertices
    posed = np.zeros_like(v)
    for slot in range(4):
        bi = body.bones[:, slot]
        w = body.weights[:, slot : slot + 1]
        transformed = np.einsum("vij,vj->vi", world_r[bi], v) + skin_t[bi]
        posed += w * transformed

    # Transform racket vertices attached to hand bone
    hr, ht = world_r[body.hand_bone], world_t[body.hand_bone]
    rk_posed = body.racket_verts @ hr.T + ht
    return posed, rk_posed


def _ball_at(track: list, frame_pos: float) -> np.ndarray | None:
    if not track:
        return None
    i = max(0, min(len(track) - 1, int(math.floor(frame_pos))))
    k = min(len(track) - 1, i + 1)
    p0, p1 = track[i], track[k]
    if p0 is None or p1 is None:
        return None
    frac = max(0.0, min(1.0, frame_pos - i))
    return (1.0 - frac) * _vec(p0) + frac * _vec(p1)


def pick_bullet_time_plan(
    scenes_dir: Path,
    rally_indices: list[int],
    clip_bounds: dict[int, tuple[float, float]],
    shots_by_rally: dict[int, list[dict]],
    *,
    style: str = "players",
    camera_mode: str = "orbit",
) -> BulletTimePlan | None:
    """Pick the single most epic climax shot among the selected rallies for a 3D transition."""
    bodies = load_bodies(scenes_dir) if style == "players" else None
    best: tuple[float, BulletTimePlan] | None = None

    for rank_pos, r_idx in enumerate(rally_indices):
        sc = load_scene(scenes_dir, r_idx)
        if sc is None:
            continue
        c_start, c_end = clip_bounds.get(r_idx, (0.0, 0.0))
        events = sc.get("events") or []
        flights = sc.get("flights") or []
        r_shots = shots_by_rally.get(r_idx, [])
        me_side = sc.get("me")
        # Need enough clip runway before morph-in and after resume for a clean transition.
        t_min = max(c_start + 0.85, float(sc["start"]) + 0.55)
        t_max = min(c_end - 0.85, float(sc["end"]) - 0.45)
        if t_max <= t_min:
            continue

        slow_span = ORBIT_SEC * SLOW_MO_RATE
        for ev_i, ev in enumerate(events):
            if ev.get("kind") != "hit":
                continue
            t_hit = float(ev["time"])
            if not (t_min <= t_hit <= t_max - slow_span):
                continue
            if ev_i < len(flights) and flights[ev_i] != "seen":
                continue
            # Prefer climax hits: late in rally, user's shot, high speed, top-ranked rally.
            progress = (t_hit - c_start) / max(1.0, c_end - c_start)
            score = progress * 4.0
            if ev.get("side") == me_side:
                score += 2.2
            if sc.get("quality") == "good":
                score += 2.5
            if rank_pos == 0:
                score += 2.0
            # Boost fast or topspin shots
            near_shot = min(
                r_shots,
                key=lambda s: abs(float(s["time"]) - t_hit),
                default=None,
            )
            if near_shot and abs(float(near_shot["time"]) - t_hit) < 0.25:
                spd = near_shot.get("speed") or 0
                score += min(3.0, spd / 28.0)
                if near_shot.get("spin") == "top":
                    score += 1.4

            # Enter slightly before contact so we witness the strike + net crossing in slow-mo.
            t_enter = max(c_start + 0.55, t_hit - 0.04)
            t_resume = min(c_end - 0.45, t_enter + slow_span)
            if t_resume <= t_enter + 0.08:
                continue

            plan = BulletTimePlan(
                rally_index=r_idx,
                t_enter=t_enter,
                t_resume=t_resume,
                scene=sc,
                bodies=bodies,
                style=style,
                camera_mode=camera_mode,
            )
            if best is None or score > best[0]:
                best = (score, plan)

    return best[1] if best else None


def make_video_backdrop(frame_bgr: np.ndarray | None, w: int, h: int) -> np.ndarray:
    """Prepare a low-frequency warm vignette once per replay."""
    scale = 120 / max(w, h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    y, x = np.ogrid[-1 : 1 : complex(size[1]), -1 : 1 : complex(size[0])]
    vignette = np.maximum(0.28, 1 - 0.38 * (x * x + y * y))
    if frame_bgr is None:
        base = (1 - 0.25 * y[..., None]) * np.array([43, 46, 49])
    else:
        small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
        base = cv2.GaussianBlur(small, (0, 0), 5) * np.array([0.36, 0.39, 0.41])
    return cv2.resize((base * vignette[..., None]).astype(np.uint8), (w, h))


def make_studio_backdrop(width: int, height: int) -> np.ndarray:
    return make_video_backdrop(None, width, height)


def _static_table_geometry() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Build static 3D table under-structure (legs + apron) and blue table top separately."""
    x_mid, z_mid = WIDTH * 0.5, LENGTH * 0.5
    under_parts = [
        # Dark slate under-frame apron (sits cleanly below the 2.5 cm top slab)
        _build_box((x_mid, -7.5, z_mid), (WIDTH - 24.0, 6.0, LENGTH - 32.0), (44, 32, 26)),
    ]
    for lx in (16.0, WIDTH - 16.0):
        for lz in (36.0, LENGTH - 36.0):
            under_parts.append(
                _build_box((lx, FLOOR * 0.5 + 2.0, lz), (5.5, -FLOOR - 12.0, 5.5), (19, 17, 16))
            )
            axis = np.array([0, 42, math.copysign(57, z_mid - lz)])
            under_parts.extend(
                [
                    _build_cylinder(
                        np.array([lx, -52, lz]) + axis / 2,
                        axis,
                        1.65,
                        np.linalg.norm(axis),
                        8,
                        (32, 29, 26),
                    ),
                    _build_cylinder(
                        np.array([lx, FLOOR + 5, lz]), np.array([1, 0, 0]), 5, 5, 16, (22, 20, 19)
                    ),
                ]
            )
    vs, fs, cs = [], [], []
    offset = 0
    for v, f, c in under_parts:
        vs.append(v)
        fs.append(f + offset)
        cs.append(c)
        offset += len(v)
    under = (np.vstack(vs), np.vstack(fs), np.vstack(cs))
    # Deep WTT broadcast blue table top (subdivided 4x6 for clean perspective)
    top = _build_box((x_mid, -1.25, z_mid), (WIDTH, 2.5, LENGTH), (153, 83, 32), subdiv_xz=(8, 14))
    verts, faces, colors = top
    centers = verts[faces].mean(axis=1)
    colors *= (0.84 + 0.08 * centers[:, 0] / WIDTH + 0.10 * centers[:, 2] / LENGTH)[:, None]
    return under, top


_TABLE_UNDER, _TABLE_TOP = _static_table_geometry()


def _project_points(
    pts: np.ndarray,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    fov_deg: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) points in Three.js coords to pixel (px, py) and depth cz."""
    d = pts - cam_pos[None, :]
    cx = d @ right
    cy = d @ up
    cz = d @ forward
    fy = (height * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    safe_z = np.where(cz > 1e-3, cz, 1e-3)
    px = width * 0.5 + fy * (cx / safe_z)
    py = height * 0.5 - fy * (cy / safe_z)
    return np.stack([px, py], axis=-1), cz


def _camera_basis(
    cam_pos: np.ndarray, forward: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = _norm(forward)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _norm(np.cross(fwd, world_up))
    up = np.cross(right, fwd)
    return right, up, fwd


def _draw_triangles(
    canvas: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    face_bgr: np.ndarray,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    fov_deg: float,
    *,
    cull_backfaces: bool = True,
    rim_bgr: tuple[float, float, float] | None = None,
) -> None:
    """Fast vectorized 3D directional + rim shaded Painter's algorithm rasterizer."""
    h, w = canvas.shape[:2]
    uv, cz = _project_points(verts, cam_pos, right, up, forward, fov_deg, w, h)

    f_z = cz[faces]
    in_front = f_z.min(axis=1) > 10.0
    if not np.any(in_front):
        return

    faces_vis = faces[in_front]
    bgr_vis = face_bgr[in_front]
    z_vis = f_z[in_front]

    tri_uv = uv[faces_vis]  # (K, 3, 2)
    # Screen-space bounding box frustum cull
    on_screen = (
        (tri_uv[:, :, 0].max(axis=1) >= -4.0)
        & (tri_uv[:, :, 0].min(axis=1) <= w + 4.0)
        & (tri_uv[:, :, 1].max(axis=1) >= -4.0)
        & (tri_uv[:, :, 1].min(axis=1) <= h + 4.0)
    )
    if not np.any(on_screen):
        return
    faces_vis = faces_vis[on_screen]
    bgr_vis = bgr_vis[on_screen]
    z_vis = z_vis[on_screen]
    tri_uv = tri_uv[on_screen]

    # Compute 3D face normals and view vectors
    v0 = verts[faces_vis[:, 0]]
    v1 = verts[faces_vis[:, 1]]
    v2 = verts[faces_vis[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    valid = n_len[:, 0] > 1e-6
    if not np.any(valid):
        return
    nrm = nrm[valid] / n_len[valid]
    bgr_vis = bgr_vis[valid]
    z_vis = z_vis[valid]
    tri_uv = tri_uv[valid]
    cent = (v0[valid] + v1[valid] + v2[valid]) * (1.0 / 3.0)

    view_dir = cam_pos[None, :] - cent
    v_len = np.linalg.norm(view_dir, axis=1, keepdims=True)
    view_dir = view_dir / np.maximum(v_len, 1e-6)
    ndotv = (nrm * view_dir).sum(axis=1)

    if cull_backfaces:
        # Keep faces oriented toward the camera; flip if winding is inverted
        front_mask = ndotv > -0.05
        if np.count_nonzero(front_mask) < len(ndotv) * 0.15:
            nrm = -nrm
            ndotv = -ndotv
            front_mask = ndotv > -0.05
        nrm = nrm[front_mask]
        ndotv = np.clip(ndotv[front_mask], 0.0, 1.0)
        bgr_vis = bgr_vis[front_mask]
        z_vis = z_vis[front_mask]
        tri_uv = tri_uv[front_mask]
    else:
        nrm = np.where(ndotv[:, None] < 0.0, -nrm, nrm)
        ndotv = np.abs(ndotv)

    if len(tri_uv) == 0:
        return

    # Studio 3-point lighting: key light + hemisphere sky/floor + crisp rim highlight
    key_dir = _norm(np.array([0.45, 0.82, 0.35], dtype=np.float32))
    fill_dir = _norm(np.array([-0.55, 0.45, -0.45], dtype=np.float32))
    diff_key = np.clip(nrm @ key_dir, 0.0, 1.0)
    diff_fill = np.clip(nrm @ fill_dir, 0.0, 1.0)
    hemi = 0.5 + 0.5 * nrm[:, 1]
    intensity = 0.28 + 0.22 * hemi + 0.58 * diff_key + 0.20 * diff_fill
    rim = np.maximum(0, 1 - np.abs(ndotv)) ** (2.2 if rim_bgr else 2.8)
    light = np.asarray(rim_bgr or (43.7, 36.1, 26.6))
    shaded = np.clip(bgr_vis * intensity[:, None] + rim[:, None] * light, 0, 255)

    # Depth sort back-to-front (Painter's algorithm)
    order = np.argsort(-z_vis.mean(axis=1))
    polys = np.round(tri_uv[order]).astype(np.int32)
    cols = shaded[order].astype(np.uint8).tolist()
    for poly, col in zip(polys, cols, strict=True):
        cv2.fillConvexPoly(canvas, poly, col)


def _draw_table_lines_and_bounces(
    canvas: np.ndarray,
    scene: dict,
    t_scene: float,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    fov_deg: float,
) -> None:
    """Draw crisp white lines on the 3D table surface and illuminated recent bounce rings."""
    h, w = canvas.shape[:2]
    scale = max(0.6, min(1.8, h / 1080.0))
    y_top = 0.15
    segments = (
        ([0.0, y_top, 0.0], [WIDTH, y_top, 0.0]),
        ([WIDTH, y_top, 0.0], [WIDTH, y_top, LENGTH]),
        ([WIDTH, y_top, LENGTH], [0.0, y_top, LENGTH]),
        ([0.0, y_top, LENGTH], [0.0, y_top, 0.0]),
        ([WIDTH * 0.5, y_top, 0.0], [WIDTH * 0.5, y_top, LENGTH]),
    )
    for a, b in segments:
        pts = np.linspace(a, b, 10, dtype=np.float32)
        uv, cz = _project_points(pts, cam_pos, right, up, forward, fov_deg, w, h)
        for i in range(len(pts) - 1):
            if cz[i] > 10.0 and cz[i + 1] > 10.0:
                p1 = tuple(np.round(uv[i]).astype(int))
                p2 = tuple(np.round(uv[i + 1]).astype(int))
                thick = (
                    max(1, int(round(2.4 * scale)))
                    if a[0] != WIDTH * 0.5
                    else max(1, int(round(1.3 * scale)))
                )
                cv2.line(canvas, p1, p2, (245, 248, 252), thick, cv2.LINE_AA)

    angles = np.linspace(0, math.tau, 48, endpoint=False)
    circle = np.stack([np.cos(angles), np.zeros_like(angles), np.sin(angles)], axis=1)

    def disc(x, z, radius, color, alpha=1.0, thickness=-1):
        points = circle * radius + [x, 0.2, z]
        uv, depth = _project_points(points, cam_pos, right, up, forward, fov_deg, w, h)
        if depth.min() <= 10:
            return
        poly = np.rint(uv).astype(np.int32)
        roi, local = _region(canvas, poly, 4)
        if not roi.size:
            return
        layer = roi.copy()
        if thickness < 0:
            cv2.fillConvexPoly(layer, local, color, cv2.LINE_AA)
        else:
            cv2.polylines(layer, [local], True, color, thickness, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0, dst=roi)

    cur = _ball_at(scene.get("ball"), (t_scene - scene["start"]) * scene["fps"])
    if cur is not None and 0 <= cur[0] <= WIDTH and 0 <= cur[2] <= LENGTH:
        height = max(0.0, float(cur[1]) - 2.0)
        sigma = 2.0 + min(height, 100.0) * 0.06
        atten = 1.0 / (1.0 + height / 38.0)
        # Concentric projected contours approximate a crisp soft contact shadow on the tabletop.
        for r in np.linspace(2.6, 0.35, 7):
            disc(
                cur[0],
                cur[2],
                sigma * r,
                (6, 5, 4),
                min(0.45, 0.34 * math.exp(-0.45 * r * r) * atten),
            )

    bounces = [
        ev
        for ev in (scene.get("events") or ())
        if ev.get("kind") == "bounce" and ev.get("at") and t_scene >= float(ev["time"])
    ]
    recent_bounces = bounces[-4:]
    n_rb = len(recent_bounces)
    for b_idx, ev in enumerate(recent_bounces):
        age = t_scene - float(ev["time"])
        x, z, _ = ev["at"]
        fade = 0.45 + 0.55 * ((b_idx + 1) / max(1, n_rb))
        disc(x, z, 4.2, (255, 224, 63), 0.28 * fade)
        disc(x, z, 2.5, (255, 224, 63), fade)
        if age < 0.55:
            u = age / 0.55
            disc(
                x,
                z,
                4.0 + 22.0 * u,
                (255, 249, 200),
                0.9 * (1.0 - smoothstep(u)),
                max(1, round(2.0 * scale)),
            )


def _region(canvas, points, pad):
    h, w = canvas.shape[:2]
    x, y = np.maximum(points.min(axis=0) - pad, 0)
    end_x, end_y = np.maximum(points.max(axis=0) + pad + 1, 0)
    return canvas[y : min(h, end_y), x : min(w, end_x)], points - np.array([x, y], np.int32)


def _draw_net(
    canvas: np.ndarray,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    fov_deg: float,
) -> None:
    """Draw translucent 3D net mesh with crisp white top tape & posts."""
    h, w = canvas.shape[:2]
    scale = max(0.6, min(1.8, h / 1080.0))
    z_net = LENGTH * 0.5
    x0, x1 = -15.25, WIDTH + 15.25
    quad = np.array(
        [[x0, 0.0, z_net], [x1, 0.0, z_net], [x1, NET, z_net], [x0, NET, z_net]],
        dtype=np.float32,
    )
    uv, cz = _project_points(quad, cam_pos, right, up, forward, fov_deg, w, h)
    if float(cz.min()) <= 10.0:
        return
    roi, poly = _region(canvas, np.rint(uv).astype(np.int32), 5)
    if not roi.size:
        return
    layer = roi.copy()
    cv2.fillConvexPoly(layer, poly, (26, 22, 18), cv2.LINE_AA)
    for a, b, c, d, count in [(0, 1, 3, 2, 70), (0, 3, 1, 2, 7)]:
        starts = np.linspace(poly[a], poly[b], count).astype(int)
        ends = np.linspace(poly[c], poly[d], count).astype(int)
        for start, end in zip(starts, ends, strict=True):
            cv2.line(layer, tuple(start), tuple(end), (114, 107, 99), 1, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.45, roi, 0.55, 0, dst=roi)
    for a, b in [(0, 3), (1, 2)]:
        for thickness, color in [(6, (49, 45, 41)), (2, (180, 172, 165))]:
            cv2.line(
                roi,
                tuple(poly[a]),
                tuple(poly[b]),
                color,
                max(1, round(thickness * scale)),
                cv2.LINE_AA,
            )

    # White top tape
    top_pts = np.linspace([x0, NET, z_net], [x1, NET, z_net], 12, dtype=np.float32)
    t_uv, t_z = _project_points(top_pts, cam_pos, right, up, forward, fov_deg, w, h)
    for i in range(len(top_pts) - 1):
        if t_z[i] > 10.0 and t_z[i + 1] > 10.0:
            cv2.line(
                canvas,
                tuple(np.round(t_uv[i]).astype(int)),
                tuple(np.round(t_uv[i + 1]).astype(int)),
                (250, 252, 255),
                max(2, int(round(3.0 * scale))),
                cv2.LINE_AA,
            )


def _draw_ball_and_3d_ribbon(
    canvas: np.ndarray,
    scene: dict,
    frame_pos: float,
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    forward: np.ndarray,
    fov_deg: float,
    show_speed: bool = False,
) -> None:
    """Draw a glowing 3D comet trajectory ribbon and illuminated 3D ball sphere."""
    h, w = canvas.shape[:2]
    scale = max(0.6, min(1.8, h / 1080.0))
    track = scene.get("ball") or []
    fps = float(scene.get("fps") or 30.0)
    cur = _ball_at(track, frame_pos)
    t_now = float(scene["start"]) + frame_pos / fps
    hit_frames = sorted(
        (float(e["time"]) - float(scene["start"])) * fps
        for e in (scene.get("events") or ())
        if e.get("kind") == "hit" and float(e["time"]) <= t_now
    )
    hit = hit_frames[-1] if hit_frames else 0.0
    # Show only the last 2 previous strokes as subtle ghost arcs (avoids clutter on long rallies).
    ghost_start = int(hit_frames[-3]) if len(hit_frames) >= 3 else 0
    start_idx = max(0, min(int(frame_pos), ghost_start))
    samples = track[start_idx : int(frame_pos) + 1]
    points = [_vec(p) if p is not None else None for p in samples]
    if cur is not None and frame_pos % 1:
        points.append(cur)
    layers = {False: [[], []], True: [[], []]}
    mid = LENGTH / 2

    def front(z):
        return (z - mid) * (cam_pos[2] - mid) >= 0

    for rel_i, (a, b) in enumerate(zip(points, points[1:], strict=False)):
        if a is None or b is None:
            continue
        i = start_idx + rel_i
        dt_step = max(0.05, min(1.0, frame_pos - i))
        speed = float(np.linalg.norm(b - a)) * fps / dt_step
        k = min(1.0, speed / 1800)
        active = int(i >= int(hit))
        color = (
            (round(77 - 51 * k), round(211 - 89 * k), 255)
            if active
            else (195, 190, 175)
        )
        if (a[2] - mid) * (b[2] - mid) < 0:
            cross = a + (b - a) * ((mid - a[2]) / (b[2] - a[2]))
            layers[front(a[2])][active].append((a, cross, color))
            a = cross
        layers[front((a[2] + b[2]) / 2)][active].append((a, b, color))

    fy = h * 0.5 / math.tan(math.radians(fov_deg) * 0.5)
    for near, groups in layers.items():
        if near:
            _draw_net(canvas, cam_pos, right, up, forward, fov_deg)
        for active, segments in enumerate(groups):
            if not segments:
                continue
            xyz = np.array([(a, b) for a, b, _ in segments]).reshape(-1, 3)
            uv, depth = _project_points(xyz, cam_pos, right, up, forward, fov_deg, w, h)
            pixels = np.rint(uv).astype(np.int32).reshape(-1, 2, 2)
            roi, local = _region(canvas, pixels.reshape(-1, 2), 32)
            if not roi.size:
                continue
            strokes = []
            for j, (a, b) in enumerate(local.reshape(-1, 2, 2)):
                z = min(depth[2 * j : 2 * j + 2])
                if z > 10:
                    thick = max(1, min(18, round((1.5 if active else 1.0) * fy / z)))
                    strokes.append((tuple(a), tuple(b), segments[j][2], thick))
            for extra, opacity in [(8, 0.10), (4, 0.18), (0, 1.0)] if active else [(0, 0.16)]:
                layer = roi.copy() if opacity < 1 else roi
                for a, b, color, thick in strokes:
                    cv2.line(layer, a, b, color, thick + round(extra * scale), cv2.LINE_AA)
                if layer is not roi:
                    cv2.addWeighted(layer, opacity, roi, 1 - opacity, 0, dst=roi)

        if cur is not None and front(cur[2]) == near:
            uv, depth = _project_points(cur[None, :], cam_pos, right, up, forward, fov_deg, w, h)
            if depth[0] > 10:
                radius = max(4, round(2.2 * fy / depth[0]))
                center = tuple(np.rint(uv[0]).astype(int))
                cv2.circle(canvas, center, radius + 1, (62, 190, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, center, radius, (255, 255, 255), -1, cv2.LINE_AA)

                if show_speed and hit_frames and 0 <= center[0] < w and 0 <= center[1] < h:
                    speed = _stroke_speed(scene, hit)
                    if speed >= 10:
                        kmh = min(145, max(12, round(speed)))
                        size = min(w, h, max(44, round(96 * min(w, h) / 1080)))
                        ring = _speed_ring(kmh, min(16, round(kmh / 4)), size)
                        x = int(np.clip(center[0] - size // 2, 0, w - size))
                        y = int(np.clip(center[1] - radius - size * 1.14, 0, h - size))
                        roi = canvas[y : y + size, x : x + size]
                        alpha = ring[..., 3:] / 255
                        roi[:] = roi * (1 - alpha) + ring[..., 2::-1] * alpha


def _stroke_speed(scene, hit):
    fps = float(scene.get("fps") or 30)
    first = max(0, math.ceil(hit - 1e-6))
    stop = first + 5
    for event in scene.get("events", ()):
        if event["kind"] == "hit":
            frame = (event["time"] - scene["start"]) * fps
            if frame > hit + 1e-6:
                stop = min(stop, math.floor(frame + 1e-6))
    points = scene["ball"][first : stop + 1]
    steps = [
        math.dist(a, b)
        for a, b in zip(points, points[1:], strict=False)
        if a is not None and b is not None
    ]
    return float(np.median(steps)) * fps * 0.036 if steps else 0


@lru_cache(maxsize=256)
def _speed_ring(kmh, bucket, size):
    d = size * 2
    image = Image.new("RGBA", (d, d))
    draw = ImageDraw.Draw(image)
    edge = (255, round(211 - 89 * bucket / 16), round(77 - 51 * bucket / 16))
    draw.ellipse((1, 1, d - 2, d - 2), (28, 22, 18, 224), edge, max(2, round(d * 0.026)))
    path = next((p for p in _BOLD_FONT_CANDIDATES if Path(p).is_file()), None)
    for label, y, scale in [(str(kmh), 0.40, 0.34 if kmh >= 100 else 0.40), ("km/h", 0.73, 0.16)]:
        px = max(1, round(d * scale))
        font = ImageFont.truetype(path, px) if path else ImageFont.load_default(size=px)
        draw.text((size, d * y), label, "white", font=font, anchor="mm")
    return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS))


def render_3d_badge(video_height: int = 1080) -> np.ndarray:
    """Render a minimal frosted ``3D REPLAY`` RGBA pill (no speed/spin text)."""
    scale = min(2.0, max(0.55, video_height / 1080.0))
    ss = 2
    k = scale * ss

    def px(v: float) -> int:
        return max(1, int(round(v * k)))

    font = None
    for p in _BOLD_FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                font = ImageFont.truetype(p, size=px(16))
                break
            except OSError:
                continue
    if font is None:
        try:
            font = ImageFont.load_default(size=px(16))
        except TypeError:
            font = ImageFont.load_default()

    label = "3D REPLAY"
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    tw = probe.textbbox((0, 0), label, font=font)[2]
    pad_x = px(14)
    dot_r = px(5)
    gap = px(9)
    pill_h = px(36)
    total_w = pad_x + dot_r * 2 + gap + tw + pad_x

    img = Image.new("RGBA", (total_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle(
        (0, 0, total_w - 1, pill_h - 1),
        radius=pill_h // 2,
        fill=(14, 19, 27, 215),
        outline=(56, 189, 248, 120),
        width=max(1, px(1.5)),
    )
    cy = pill_h // 2
    draw.ellipse((pad_x, cy - dot_r, pad_x + dot_r * 2, cy + dot_r), fill=(56, 189, 248, 255))
    draw.text(
        (pad_x + dot_r * 2 + gap, cy),
        label,
        fill=(241, 245, 249, 255),
        font=font,
        anchor="lm",
    )
    return np.asarray(
        img.resize((max(1, total_w // ss), max(1, pill_h // ss)), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )


def render_3d_frame(
    scene: dict,
    bodies: dict[str, BodyMesh] | None,
    t_scene: float,
    cam_pos: np.ndarray,
    cam_forward: np.ndarray,
    fov_deg: float,
    width: int,
    height: int,
    backdrop: np.ndarray,
    show_speed: bool = False,
) -> np.ndarray:
    """Render one full 1080p 3D arena frame (table, net, skinned players, rackets & 3D ball)."""
    canvas = backdrop.copy()
    right, up, fwd = _camera_basis(cam_pos, cam_forward)


    fps = float(scene.get("fps") or 30.0)
    frame_pos = max(0.0, (t_scene - float(scene["start"])) * fps)

    # Assemble opaque 3D meshes: table under-frame, table top, and both skinned players + rackets
    me_side = scene.get("me") or "near"
    players_data = scene.get("players") or {}

    far_meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    near_meshes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    rims = {}
    if bodies is not None:
        for side in ("far", "near"):
            mv = players_data.get(side)
            if not mv or not mv.get("root"):
                continue
            body_key = "me" if side == me_side else "rival"
            bm = bodies[body_key]
            try:
                pv, rv = skin_body(bm, mv, frame_pos)
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            rims[side] = (78, 89, 29) if body_key == "me" else (28, 62, 95)
            feet = pv[pv[:, 1] <= pv[:, 1].min() + 10]
            origin = feet.mean(axis=0)
            origin[1] = FLOOR + 0.5
            uv, depth = _project_points(
                origin[None], cam_pos, right, up, fwd, fov_deg, width, height
            )
            if depth[0] > 10:
                r = round(20 * height / (depth[0] * math.tan(math.radians(fov_deg / 2))))
                x, y = np.rint(uv[0]).astype(int)
                left, top = max(0, x - r), max(0, y - r)
                roi = canvas[top : max(0, y + r), left : max(0, x + r)]
                if roi.size:
                    dy, dx = np.ogrid[
                        top - y : top - y + roi.shape[0], left - x : left - x + roi.shape[1]
                    ]
                    mask = np.maximum(0, 1 - (dx**2 + 12 * dy**2) / r**2)
                    roi[:] = roi * (1 - 0.48 * mask[..., None] ** 2)
            entry = [
                (pv, bm.faces, bm.face_bgr),
                (rv, bm.racket_faces, bm.racket_bgr),
            ]
            if side == "far":
                far_meshes.extend(entry)
            else:
                near_meshes.extend(entry)

    # Determine which side of the net (Z = LENGTH/2) is farther from the camera
    cam_on_near = float(cam_pos[2]) >= LENGTH * 0.5
    back_side = far_meshes if cam_on_near else near_meshes
    front_side = near_meshes if cam_on_near else far_meshes

    def _merge(items: list[tuple[np.ndarray, np.ndarray, np.ndarray]]):
        vs, fs, cs = [], [], []
        off = 0
        for v, f, c in items:
            vs.append(v)
            fs.append(f + off)
            cs.append(c)
            off += len(v)
        return np.vstack(vs), np.vstack(fs), np.vstack(cs)

    # 1. Back-side player (behind the table)
    if back_side:
        bv, bf, bc = _merge(back_side)
        _draw_triangles(
            canvas,
            bv,
            bf,
            bc,
            cam_pos,
            right,
            up,
            fwd,
            fov_deg,
            rim_bgr=rims["far" if cam_on_near else "near"],
        )

    # 2. Table under-structure (legs & apron), then blue table top + white lines & bounce rings
    uv_u, uf_u, uc_u = _TABLE_UNDER
    _draw_triangles(canvas, uv_u, uf_u, uc_u, cam_pos, right, up, fwd, fov_deg, cull_backfaces=True)
    uv_t, uf_t, uc_t = _TABLE_TOP
    _draw_triangles(canvas, uv_t, uf_t, uc_t, cam_pos, right, up, fwd, fov_deg, cull_backfaces=True)
    _draw_table_lines_and_bounces(canvas, scene, t_scene, cam_pos, right, up, fwd, fov_deg)

    # 3. Translucent net across the middle of the table
    _draw_ball_and_3d_ribbon(canvas, scene, frame_pos, cam_pos, right, up, fwd, fov_deg, show_speed)

    # 4. Front-side player draws cleanly over the table & net
    if front_side:
        fv, ff, fc = _merge(front_side)
        _draw_triangles(
            canvas,
            fv,
            ff,
            fc,
            cam_pos,
            right,
            up,
            fwd,
            fov_deg,
            rim_bgr=rims["near" if cam_on_near else "far"],
        )

    return canvas


def orbit_camera_pose(
    scene_cam: dict,
    orbit_frac: float,
    orbit_deg: float = 118.0,
    *,
    camera_mode: str = "orbit",
    scene: dict | None = None,
    t_scene: float = 0.0,
    aspect: float = 16 / 9,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute smooth Matrix-style camera orbit starting & ending at exact real video camera."""
    pos0 = _vec(scene_cam["position"])
    fwd0 = _norm(_vec(scene_cam["forward"]))
    fov0 = float(scene_cam.get("fov") or 40.0)

    # Exact point the real camera looks at near table depth, so target0 -> CENTER never drifts off.
    dist0 = max(120.0, float(np.dot(CENTER - pos0, fwd0)))
    target0 = pos0 + fwd0 * dist0

    if orbit_frac <= 0 or orbit_frac >= 1:
        return pos0, fwd0, fov0
    sweep = math.sin(math.pi * orbit_frac) ** 2
    follow = camera_mode == "follow"
    focus = CENTER.copy()
    if follow and scene and scene.get("ball") and scene.get("start") is not None:
        fps = float(scene.get("fps") or 30.0)
        fp = (t_scene - float(scene["start"])) * fps
        nearby = [_ball_at(scene["ball"], fp + i) for i in (-1, -0.5, 0, 0.5, 1)]
        visible = [p for p in nearby if p is not None]
        if visible:
            focus = 0.88 * np.mean(visible, axis=0) + 0.12 * CENTER
    elif not follow:
        focus[1] = -12
    rel = pos0 - CENTER
    angle = math.atan2(rel[0], rel[2])
    goal = math.radians(72 if follow else 48) * math.copysign(1, rel[0])
    if rel[2] < 0:
        goal = math.copysign(math.pi, goal) - goal
    angle += sweep * (goal - angle) * min(1.0, abs(orbit_deg) / 90)
    radius = (235 if follow else 430) * max(1.0, (0.75 if follow else 1.24) / aspect)
    distance = (1 - sweep) * math.hypot(rel[0], rel[2]) + sweep * radius
    pos = CENTER + np.array(
        [
            distance * math.sin(angle),
            (1 - sweep) * rel[1] + sweep * radius * (0.32 if follow else 0.49),
            distance * math.cos(angle),
        ],
        dtype=np.float32,
    )
    if follow:
        pos += sweep * (focus - CENTER)
    target = (1 - sweep) * target0 + sweep * focus
    return pos, _norm(target - pos), (1 - sweep) * fov0 + sweep * (34 if follow else 40)


def write_bullet_time_audio(path: Path, duration_sec: float, sample_rate: int = 48000) -> None:
    """Synthesize a subtle, tasteful cinema slow-mo whoosh + soft low ambient bed (stereo WAV)."""
    n = max(1, int(round(duration_sec * sample_rate)))
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)

    # Gentle deep sub-bass pad (55 Hz + 82.4 Hz) with smooth fade-in/out envelope
    env = np.minimum(1.0, t / 0.35) * np.minimum(1.0, (duration_sec - t) / 0.35)
    pad = (
        0.55 * np.sin(2.0 * math.pi * 55.0 * t)
        + 0.30 * np.sin(2.0 * math.pi * 82.4 * t)
        + 0.15 * np.sin(2.0 * math.pi * 110.0 * t)
    ) * env

    # Subtle filtered air whoosh at morph-in and morph-out transitions
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(n).astype(np.float32)
    # Cheap 1-pole low-pass via cumulative smoothing (kernel ~ 40 samples -> silky air sound)
    kernel = np.hanning(65).astype(np.float32)
    kernel /= kernel.sum()
    soft_air = np.convolve(noise, kernel, mode="same")
    whoosh_in = np.exp(-((t - 0.28) / 0.18) ** 2)
    whoosh_out = np.exp(-((t - (duration_sec - 0.28)) / 0.18) ** 2)
    whoosh = soft_air * (whoosh_in + whoosh_out) * 1.4

    sig = (pad * 0.11 + whoosh * 0.16).clip(-0.85, 0.85)
    pcm = (sig * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).ravel()

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(stereo.tobytes())


def full_rally_camera_pose(
    scene: dict, t_scene: float, *, camera_mode: str = "cinematic", aspect: float = 16 / 9
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pan around the table and ease into the fastest stroke."""
    start, end = scene["start"], scene["end"]
    fps = float(scene.get("fps") or 30)
    elapsed = t_scene - start
    duration = max(0.001, end - start)
    angle = math.radians((24 if aspect < 1 else 50) + 16 * smoothstep(elapsed / duration) - 8)
    wide = CENTER.copy()
    wide[1] = -9
    radius = 420 * max(1, 1.14 / aspect)
    offset = np.array([math.sin(angle), 0.54, math.cos(angle)]) * radius
    blend = 0.0
    if camera_mode == "follow":
        blend = 1.0
    elif camera_mode == "cinematic":
        hits = [e["time"] - start for e in scene.get("events", ()) if e["kind"] == "hit"]
        peak = max(hits, key=lambda t: _stroke_speed(scene, t * fps), default=duration / 2)
        half = min(0.7, duration / 2)
        peak = np.clip(peak + 0.13, half, duration - half)
        blend = smoothstep((half - abs(elapsed - peak)) / (0.78 * half))
    elif camera_mode != "wide":
        raise ValueError("Modo de cámara desconocido")
    if not blend:
        return wide + offset, _norm(-offset), 40.0
    samples = [_ball_at(scene["ball"], (elapsed + i / 40) * fps) for i in range(-4, 5)]
    visible = [p for p in samples if p is not None]
    focus = 0.90 * np.mean(visible, axis=0) + 0.10 * CENTER if visible else CENTER
    close = np.array([195.0, 68.0, 78.0]) * max(1, 0.84 / aspect)
    target = wide + blend * (focus - wide)
    offset += blend * (close - offset)
    return target + offset, _norm(-offset), 40 - 6 * blend
