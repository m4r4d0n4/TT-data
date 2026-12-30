"""Vectorized synthetic dataset generator and real-match canonical ray extractor.

Both synthetic training trajectories and real match strokes from ``data/matches/`` are
converted into the EXACT same camera-invariant canonical right-handed frame:
  - Origin at the estimated bounce point ``(xb, yb, 0)`` in RH table coordinates.
  - Rotated around ``+Z`` so the horizontal flight direction aligns with ``+Y``.
  - Timestamps ``dt = t - t_bounce_est`` in seconds (``< 0`` pre-bounce, ``> 0`` post-bounce).
  - Observations are undistorted 3D unit rays ``(rx, ry, rz)`` plus optical center ``cam_pos``.

This avoids feeding ``story.json``'s prior-biased ``pushes`` as input features (they are only
used as a wide ``spin.FAR`` pixel gate to reject unrelated detections) and ensures full
invariance across camera positions, focal lengths, and shot directions (near/far, cross-court).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.spin_dl.physics import (
    BALL_RADIUS_CM,
    DEFAULT_DRAG,
    DEFAULT_MAGNUS,
    DEFAULT_YAW_DAMP,
    PhysicsParams,
    rh_to_world,
    rk4_step,
    spin_to_rh,
    world_to_rh,
)
from tt_data.pipeline import analysis, flight, report, spin, story, strokes

RAD_PER_RPS = 2.0 * math.pi
MAX_SEQ_LEN = 32
FEATURE_DIM = 10  # [rx, ry, rz, cx/500, cy/500, cz/500, dt, is_post, is_serve, valid]


@dataclass
class RealStrokeSample:
    match_id: str
    match_name: str
    rally: int
    stroke_idx: int
    is_serve: bool
    mine: bool
    t_hit: float
    t_bounce: float
    t_next: float
    cam_pos_c: np.ndarray  # (3,) canonical RH optical center (cm)
    rays_c: np.ndarray  # (N, 3) canonical RH unit rays
    dt: np.ndarray  # (N,) relative to estimated bounce (s)
    is_post: np.ndarray  # (N,) bool
    sigma_rad: float
    v1_spin: str | None
    features: np.ndarray  # (MAX_SEQ_LEN, FEATURE_DIM) float32
    length: int
    # Extra geometry for debugging / labeling clip extraction
    hit_world: np.ndarray  # (3,)
    bounce_world: np.ndarray  # (3,)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def canonicalize_rays(
    cam_pos_rh: np.ndarray,
    rays_rh: np.ndarray,
    bounce_xy_rh: np.ndarray,
    flight_dir_xy_rh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Shift horizontally to ``bounce_xy_rh`` and rotate around ``+Z`` so flight goes ``+Y``."""
    phi = math.atan2(float(flight_dir_xy_rh[1]), float(flight_dir_xy_rh[0]))
    # Rotate by (pi/2 - phi) so angle phi maps to pi/2 (+Y axis)
    rot_angle = math.pi / 2.0 - phi
    rot = _rot_z(rot_angle)
    shift = np.array([bounce_xy_rh[0], bounce_xy_rh[1], 0.0], dtype=float)
    cam_c = (cam_pos_rh - shift) @ rot.T
    rays_c = rays_rh @ rot.T
    rays_c = rays_c / np.maximum(np.linalg.norm(rays_c, axis=-1, keepdims=True), 1e-9)
    return cam_c, rays_c, rot_angle


def pack_features(
    cam_pos_c: np.ndarray,
    rays_c: np.ndarray,
    dt: np.ndarray,
    is_post: np.ndarray,
    is_serve: bool,
    max_len: int = MAX_SEQ_LEN,
) -> tuple[np.ndarray, int]:
    """Pack variable-length canonical ray sequence into fixed ``(max_len, FEATURE_DIM)`` tensor."""
    n = len(dt)
    if n > max_len:
        # Keep observations closest to the bounce where spin signal is strongest
        keep = np.argsort(np.abs(dt))[:max_len]
        keep.sort()
        rays_c, dt, is_post = rays_c[keep], dt[keep], is_post[keep]
        n = max_len
    feats = np.zeros((max_len, FEATURE_DIM), dtype=np.float32)
    if n > 0:
        feats[:n, 0:3] = rays_c.astype(np.float32)
        feats[:n, 3:6] = (cam_pos_c / 500.0).astype(np.float32)
        feats[:n, 6] = dt.astype(np.float32)
        feats[:n, 7] = is_post.astype(np.float32)
        feats[:n, 8] = 1.0 if is_serve else 0.0
        feats[:n, 9] = 1.0
    return feats, n


def extract_real_strokes(
    data_dir: Path,
    min_pre: int = 2,
    min_post: int = 2,
) -> list[RealStrokeSample]:
    """Extract canonical ray sequences for all eligible rally strokes and serves in ``data/``."""
    out: list[RealStrokeSample] = []
    matches_dir = data_dir / "matches"
    if not matches_dir.is_dir():
        return out

    for folder in sorted(matches_dir.iterdir()):
        if not (folder / "story.json").exists():
            continue
        meta = json.loads((folder / "match.json").read_text(encoding="utf-8"))
        base = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
        extra = json.loads((folder / "strokes.json").read_text(encoding="utf-8"))
        told = json.loads((folder / "story.json").read_text(encoding="utf-8"))
        data = base | extra

        width = meta.get("width") or 1920
        height = meta.get("height") or 1080
        scale = width / 1920
        camera = story.camera_from(told["camera"])
        cam_pos_rh = world_to_rh(camera.position)
        sigma_rad = float(1.5 * scale / camera.focal)
        size = np.array([1.0, width, height])
        ball = np.array(strokes.path_of(data.get("trail", ())), dtype=float).reshape(-1, 3) * size

        left = (meta.get("calibration") or {}).get("scoreboard_left_side", "near")
        points = analysis.read_points(folder / "analysis.json", left)
        results = report.outcomes(data, points, told)
        sides = data["sides"]

        v1_spins: dict[tuple[int, float], str | None] = {}
        spins_path = folder / "spins.json"
        if spins_path.exists():
            sp_data = json.loads(spins_path.read_text(encoding="utf-8"))
            for entry in (sp_data.get("rallies") or {}).values():
                for s in entry.get("strokes", ()):
                    v1_spins[(s["rally"], round(s["time"], 2))] = s["spin"]

        for r_idx, stories in enumerate(told["rallies"]):
            winner = results[r_idx][0]
            if winner == "none":
                continue
            tale, _ = story.pick(stories, report.end_of(winner, sides[r_idx]))
            if not tale or tale["checks"].count("wrong") > 0.45 * len(tale["checks"]):
                continue
            nodes = tale["nodes"]
            pts = np.array([n["at"] for n in nodes])
            ts = np.array([n["time"] for n in nodes])
            pushes = np.array(tale["pushes"])

            for i in range(len(nodes) - 1):
                ev = nodes[i].get("event") or nodes[i].get("kind")
                ev1 = nodes[i + 1].get("event") or nodes[i + 1].get("kind")
                if ev == "hit" and ev1 == "bounce":
                    i_hit, i_start, i_bounce = i, i, i + 1
                    is_serve = False
                elif (
                    ev == "serve"
                    and i + 2 < len(nodes)
                    and ev1 == "own"
                    and (nodes[i + 2].get("event") or nodes[i + 2].get("kind")) == "bounce"
                ):
                    i_hit, i_start, i_bounce = i, i + 1, i + 2
                    is_serve = True
                else:
                    continue

                t0, tb = float(ts[i_start]), float(ts[i_bounce])
                t_next = float(ts[i_bounce + 1]) if i_bounce + 1 < len(nodes) else tb
                if tb - t0 < 0.08 or t_next - tb < 0.03:
                    continue

                pre_mask = (ball[:, 0] > t0 + 0.015) & (ball[:, 0] < tb - 0.01)
                pre_s = ball[pre_mask]
                if len(pre_s):
                    exp = camera.project(flight.along(pts, ts, pushes, pre_s[:, 0]))
                    pre_s = pre_s[np.linalg.norm(exp - pre_s[:, 1:], axis=1) < spin.FAR * scale]

                post_mask = (ball[:, 0] > tb + 0.015) & (ball[:, 0] < t_next - 0.01)
                post_s = ball[post_mask]
                if len(post_s):
                    exp = camera.project(flight.along(pts, ts, pushes, post_s[:, 0]))
                    post_s = post_s[
                        np.linalg.norm(exp - post_s[:, 1:], axis=1) < spin.FAR * scale
                    ]

                if len(pre_s) < min_pre or len(post_s) < min_post:
                    continue

                both = np.vstack([pre_s, post_s])
                is_post = np.r_[np.zeros(len(pre_s), dtype=bool), np.ones(len(post_s), dtype=bool)]
                dt = both[:, 0] - tb

                # Convert undistorted 2D pixels -> unit 3D world rays -> RH rays
                flat = (camera.straighten(both[:, 1:]) - camera.centre) / camera.focal
                cam_rays = np.c_[flat, np.ones(len(flat))] @ camera.rotation
                cam_rays = cam_rays / np.linalg.norm(cam_rays, axis=1, keepdims=True)
                rays_rh = world_to_rh(cam_rays)

                start_rh = world_to_rh(pts[i_start])
                bounce_rh_pt = world_to_rh(pts[i_bounce])
                flight_xy = bounce_rh_pt[:2] - start_rh[:2]
                if np.linalg.norm(flight_xy) < 10.0:
                    continue

                cam_c, rays_c, _ = canonicalize_rays(
                    cam_pos_rh, rays_rh, bounce_rh_pt[:2], flight_xy
                )
                feats, length = pack_features(cam_c, rays_c, dt, is_post, is_serve)

                t_key = round(float(ts[i_hit]), 2)
                v1 = next(
                    (
                        v
                        for (r, tk), v in v1_spins.items()
                        if r == r_idx and abs(tk - t_key) < 0.09
                    ),
                    None,
                )
                out.append(
                    RealStrokeSample(
                        match_id=folder.name,
                        match_name=meta.get("name", folder.name),
                        rally=r_idx,
                        stroke_idx=i_hit,
                        is_serve=is_serve,
                        mine=nodes[i_hit]["side"] == sides[r_idx],
                        t_hit=float(ts[i_hit]),
                        t_bounce=tb,
                        t_next=t_next,
                        cam_pos_c=cam_c,
                        rays_c=rays_c,
                        dt=dt,
                        is_post=is_post,
                        sigma_rad=sigma_rad,
                        v1_spin=v1,
                        features=feats,
                        length=length,
                        hit_world=pts[i_hit].copy(),
                        bounce_world=pts[i_bounce].copy(),
                    )
                )
    return out


def _batch_integrate_rh(
    pos0: np.ndarray,
    vel0: np.ndarray,
    omega0: np.ndarray,
    t_end: np.ndarray,
    t_query: np.ndarray,
    valid_mask: np.ndarray,
    params_batch: dict[str, np.ndarray],
    n_steps: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RK4 integration of ``B`` trajectories from ``t=0`` to ``t_end`` (can be < 0).

    ``t_query`` has shape ``(B, K)`` with values between ``0`` and ``t_end`` where ``valid_mask``.
    Returns ``(pts_query (B, K, 3), end_vel (B, 3), end_omega (B, 3))``.
    """
    bsz, k_pts = t_query.shape
    dt = t_end / n_steps  # (B,)
    drag = params_batch["drag"][:, None]
    magnus = params_batch["magnus"][:, None]
    decay = np.exp(-params_batch["spin_decay"] * np.abs(dt))[:, None]
    half_decay = np.sqrt(decay)

    def accel(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        spd = np.linalg.norm(v, axis=-1, keepdims=True)
        a = -drag * spd * v + magnus * np.cross(w, v)
        a[:, 2] += -981.0
        return a

    grid_pts = np.empty((n_steps + 1, bsz, 3), dtype=np.float64)
    pos = pos0.copy()
    vel = vel0.copy()
    omega = omega0.copy()
    grid_pts[0] = pos
    dt_col = dt[:, None]
    # Note: spin decays forward in time; when integrating backward (dt < 0), spin grows slightly
    step_decay = np.where(dt_col >= 0.0, decay, 1.0 / np.maximum(decay, 1e-6))
    step_half = np.where(dt_col >= 0.0, half_decay, 1.0 / np.maximum(half_decay, 1e-6))

    for s in range(n_steps):
        k1_v = accel(vel, omega)
        k1_p = vel
        w_mid = omega * step_half
        v2 = vel + 0.5 * dt_col * k1_v
        k2_v = accel(v2, w_mid)
        v3 = vel + 0.5 * dt_col * k2_v
        k3_v = accel(v3, w_mid)
        w_end = omega * step_decay
        v4 = vel + dt_col * k3_v
        k4_v = accel(v4, w_end)
        pos = pos + (dt_col / 6.0) * (k1_p + 2.0 * v2 + 2.0 * v3 + v4)
        vel = vel + (dt_col / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        omega = w_end
        grid_pts[s + 1] = pos

    # Linear interpolation on normalized progress u in [0, n_steps]
    safe_end = np.where(np.abs(t_end) > 1e-6, t_end, 1.0)[:, None]
    u = np.clip(t_query / safe_end * n_steps, 0.0, n_steps - 1e-6)
    idx0 = np.floor(u).astype(np.int64)
    frac = (u - idx0)[..., None]
    batch_idx = np.arange(bsz)[:, None]
    p0 = grid_pts[idx0, batch_idx]  # (B, K, 3)
    p1 = grid_pts[idx0 + 1, batch_idx]
    pts_q = p0 + frac * (p1 - p0)
    pts_q = np.where(valid_mask[..., None], pts_q, 0.0)
    return pts_q, vel, omega


def _batch_bounce_rh(
    vel_in: np.ndarray,
    omega_in: np.ndarray,
    friction: np.ndarray,
    restitution: np.ndarray,
    yaw_damp: float = DEFAULT_YAW_DAMP,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized hollow-sphere bounce with per-sample ``friction`` and ``restitution``."""
    r = BALL_RADIUS_CM
    alpha = 2.0 / 3.0
    vz_in = vel_in[:, 2]
    j_n = np.maximum(0.0, (1.0 + restitution) * (-vz_in))
    vc_x = vel_in[:, 0] - r * omega_in[:, 1]
    vc_y = vel_in[:, 1] + r * omega_in[:, 0]
    vc_norm = np.hypot(vc_x, vc_y)

    roll_factor = alpha / (1.0 + alpha)
    j_roll = roll_factor * vc_norm
    j_max = friction * j_n
    safe_vc = np.where(vc_norm > 1e-9, vc_norm, 1.0)
    scale = np.where(
        vc_norm <= 1e-9, 0.0, np.where(j_roll <= j_max, roll_factor, j_max / safe_vc)
    )
    jt_x = -scale * vc_x
    jt_y = -scale * vc_y

    v_out = np.stack([vel_in[:, 0] + jt_x, vel_in[:, 1] + jt_y, -restitution * vz_in], axis=-1)
    spin_gain = 1.0 / (alpha * r)
    w_out = np.stack(
        [
            omega_in[:, 0] + spin_gain * jt_y,
            omega_in[:, 1] - spin_gain * jt_x,
            (1.0 - yaw_damp) * omega_in[:, 2],
        ],
        axis=-1,
    )
    return v_out, w_out


def generate_synthetic_dataset(
    n_samples: int,
    seed: int = 42,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    """Generate ``n_samples`` bounce-anchored canonical synthetic trajectories with realistic noise.

    Calibrated to real TT-data observations:
      - Mix of amateur angled cameras (75%) and pro telephoto behind cameras (25%).
      - Mix of rally strokes (75%) and serves (25%).
      - 3D spin ``(w_top, w_roll, w_yaw)`` covering topspin, backspin, neutral, and sidespin combos.
      - Per-sample domain randomization of ``(mu, e, drag, magnus)``, WASB pixel noise (0.8–3.0 px),
        frame dropout, bounce timing/position jitter, and 3% false-positive outlier rays.
    """
    rng = np.random.default_rng(seed)

    all_features = np.zeros((n_samples, MAX_SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    all_lengths = np.zeros(n_samples, dtype=np.int64)
    all_spin_rps = np.zeros((n_samples, 3), dtype=np.float32)  # (w_top, w_roll, w_yaw)
    all_vel_in = np.zeros((n_samples, 3), dtype=np.float32)  # canonical RH incoming vel at bounce
    all_bounce_off = np.zeros((n_samples, 3), dtype=np.float32)  # (dx_b, dy_b, dt_b) true offset
    all_is_serve = np.zeros(n_samples, dtype=np.bool_)
    all_cam_type = np.zeros(n_samples, dtype=np.int64)  # 0=amateur_angled, 1=pro_behind

    written = 0
    while written < n_samples:
        bsz = min(batch_size, n_samples - written)
        is_serve = rng.random(bsz) < 0.25

        # 1. Sample realistic incoming bounce velocity in canonical RH frame (flying along +Y)
        vx_in = rng.normal(0.0, 28.0, size=bsz)
        vy_in = np.where(
            is_serve,
            rng.uniform(180.0, 520.0, size=bsz),
            rng.uniform(240.0, 960.0, size=bsz),
        )
        vz_in = np.where(
            is_serve,
            -rng.uniform(160.0, 380.0, size=bsz),
            -rng.uniform(150.0, 460.0, size=bsz),
        )
        vel_in = np.stack([vx_in, vy_in, vz_in], axis=-1)

        # 2. Sample diverse 3D spin regimes (rps)
        regime = rng.choice(4, size=bsz, p=[0.35, 0.35, 0.15, 0.15])
        w_top_rps = np.where(
            regime == 0,
            rng.uniform(14.0, 82.0, size=bsz),  # topspin
            np.where(
                regime == 1,
                -rng.uniform(14.0, 72.0, size=bsz),  # backspin
                np.where(
                    regime == 2,
                    rng.uniform(-11.0, 11.0, size=bsz),  # flat / neutral
                    rng.uniform(-55.0, 65.0, size=bsz),  # mixed pendulum / heavy side
                ),
            ),
        )
        has_side = (regime == 3) | (rng.random(bsz) < 0.45)
        w_roll_rps = np.where(has_side, rng.uniform(-42.0, 42.0, size=bsz), rng.normal(0, 4.0, bsz))
        w_yaw_rps = np.where(has_side, rng.uniform(-45.0, 45.0, size=bsz), rng.normal(0, 4.0, bsz))
        spin_rps = np.stack([w_top_rps, w_roll_rps, w_yaw_rps], axis=-1)
        spin_rad = spin_rps * RAD_PER_RPS
        omega_in = spin_to_rh(spin_rad, vel_in)

        # 3. Domain randomization of physical constants
        drag = rng.uniform(DEFAULT_DRAG * 0.85, DEFAULT_DRAG * 1.15, size=bsz)
        magnus = rng.uniform(DEFAULT_MAGNUS * 0.82, DEFAULT_MAGNUS * 1.18, size=bsz)
        friction = rng.uniform(0.20, 0.38, size=bsz)
        restitution = rng.uniform(0.80, 0.92, size=bsz)
        spin_decay = rng.uniform(0.02, 0.14, size=bsz)
        params_b = dict(drag=drag, magnus=magnus, spin_decay=spin_decay)

        # 4. Pre-bounce and post-bounce durations matched to our real audit
        pre_span = rng.uniform(0.20, 0.60, size=bsz)
        post_span = rng.uniform(0.11, 0.42, size=bsz)
        fps = rng.choice([25.0, 30.0, 30.0, 30.0, 60.0], size=bsz)
        frame_dt = 1.0 / fps
        phase = rng.uniform(0.0, 1.0, size=bsz) * frame_dt

        # Build sample timestamps pre (< 0) and post (> 0)
        k_pre, k_post = 18, 14
        idx_pre = np.arange(1, k_pre + 1)[None, :]
        t_pre = -(phase[:, None] + (idx_pre - 1) * frame_dt[:, None])
        # Keep inside (-pre_span + 0.015, -0.01)
        valid_pre = (t_pre < -0.01) & (t_pre > -(pre_span[:, None] - 0.015))

        idx_post = np.arange(1, k_post + 1)[None, :]
        t_post = (frame_dt[:, None] - phase[:, None]) + (idx_post - 1) * frame_dt[:, None]
        valid_post = (t_post > 0.01) & (t_post < (post_span[:, None] - 0.01))

        # Apply realistic WASB frame dropouts (10-35% missing + occasional contiguous gap)
        drop_rate = rng.uniform(0.05, 0.35, size=(bsz, 1))
        valid_pre &= rng.random((bsz, k_pre)) > drop_rate
        valid_post &= rng.random((bsz, k_post)) > drop_rate
        # Contiguous occlusion burst on ~25% of strokes
        occ = rng.random(bsz) < 0.25
        occ_start = rng.integers(0, k_pre - 3, size=bsz)
        occ_len = rng.integers(2, 5, size=bsz)
        grid_k = np.arange(k_pre)[None, :]
        in_occ = (grid_k >= occ_start[:, None]) & (grid_k < (occ_start + occ_len)[:, None])
        valid_pre &= ~(occ[:, None] & in_occ)

        # Require >= 2 pre and >= 2 post (guaranteed by re-enabling random valid frames if sparse)
        for mask, t_arr, span_arr, sign in (
            (valid_pre, t_pre, pre_span, -1.0),
            (valid_post, t_post, post_span, 1.0),
        ):
            too_few = mask.sum(axis=1) < 2
            if np.any(too_few):
                in_bounds = (
                    (t_arr < -0.01) & (t_arr > -(span_arr[:, None] - 0.015))
                    if sign < 0
                    else (t_arr > 0.01) & (t_arr < (span_arr[:, None] - 0.01))
                )
                mask[too_few] = in_bounds[too_few]

        # 5. Integrate exact bounce-anchored 3D physics
        pos_b = np.zeros((bsz, 3), dtype=np.float64)
        pos_b[:, 2] = BALL_RADIUS_CM

        pts_pre, _, _ = _batch_integrate_rh(
            pos_b, vel_in, omega_in, -pre_span, t_pre, valid_pre, params_b, n_steps=32
        )
        vel_out, omega_out = _batch_bounce_rh(vel_in, omega_in, friction, restitution)
        pts_post, _, _ = _batch_integrate_rh(
            pos_b, vel_out, omega_out, post_span, t_post, valid_post, params_b, n_steps=24
        )

        # 6. Sample realistic camera viewpoints (75% amateur angled, 25% pro telephoto behind)
        is_pro = rng.random(bsz) < 0.25
        dist = np.where(is_pro, rng.uniform(1100.0, 1850.0, bsz), rng.uniform(450.0, 850.0, bsz))
        elev = np.radians(
            np.where(is_pro, rng.uniform(16.0, 28.0, bsz), rng.uniform(5.0, 16.0, bsz))
        )
        az_mag = np.radians(
            np.where(is_pro, rng.uniform(0.0, 10.0, bsz), rng.uniform(14.0, 46.0, bsz))
        )
        # Camera can sit behind either player (facing +Y or -Y) and left or right of table
        az_side = rng.choice([-1.0, 1.0], size=bsz)
        behind_sign = rng.choice([-1.0, 1.0], size=bsz)
        cam_x = dist * np.cos(elev) * np.sin(az_mag) * az_side
        cam_y = dist * np.cos(elev) * np.cos(az_mag) * behind_sign
        cam_z = dist * np.sin(elev)
        cam_pos = np.stack([cam_x, cam_y, cam_z], axis=-1)  # (B, 3)

        focal = np.where(is_pro, rng.uniform(2400.0, 4000.0, bsz), rng.uniform(1050.0, 1750.0, bsz))
        px_noise = rng.uniform(0.8, 2.8, size=bsz)
        sigma_rad = px_noise / focal  # (B,)

        # 7. Corrupt rays with angular WASB noise, occasional outliers, and bounce estimate jitter
        pts_all = np.concatenate([pts_pre, pts_post], axis=1)  # (B, 32, 3)
        t_all = np.concatenate([t_pre, t_post], axis=1)  # (B, 32)
        valid_all = np.concatenate([valid_pre, valid_post], axis=1)  # (B, 32)
        post_flag = np.concatenate(
            [np.zeros((bsz, k_pre), dtype=bool), np.ones((bsz, k_post), dtype=bool)], axis=1
        )

        # Bounce estimate jitter (simulates story.json imperfect bounce xy and time +-15ms)
        est_dx = rng.normal(0.0, 6.0, size=bsz)
        est_dy = rng.normal(0.0, 8.0, size=bsz)
        est_dt = rng.normal(0.0, 0.012, size=bsz)
        # Small random yaw jitter of estimated shot direction (+-6 deg)
        dir_jitter = rng.normal(0.0, math.radians(5.0), size=bsz)
        cos_j, sin_j = np.cos(dir_jitter), np.sin(dir_jitter)

        # True unit rays from cam_pos to 3D ball points
        diff = pts_all - cam_pos[:, None, :]
        dist_p = np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), 1e-6)
        rays = diff / dist_p

        # Add isotropic angular Gaussian noise + 3% outlier false positives (6-14 px)
        noise = rng.normal(0.0, 1.0, size=rays.shape) * sigma_rad[:, None, None]
        is_outlier = rng.random((bsz, k_pre + k_post)) < 0.03
        out_noise = rng.normal(0.0, 1.0, size=rays.shape) * (8.0 / focal[:, None, None])
        rays = rays + np.where(is_outlier[..., None], out_noise, noise)
        # Also mild camera calibration tilt noise (~0.15 deg per sample)
        cal_tilt = rng.normal(0.0, math.radians(0.15), size=(bsz, 1, 3))
        rays = rays + cal_tilt
        rays = rays / np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-9)

        # Apply bounce shift & direction jitter to cam_pos, rays, and targets
        cam_shifted = cam_pos.copy()
        cam_shifted[:, 0] -= est_dx
        cam_shifted[:, 1] -= est_dy

        # Rotate vectors around Z by dir_jitter
        def rot_batch(v: np.ndarray, c: np.ndarray = cos_j, s: np.ndarray = sin_j) -> np.ndarray:
            rx = c[:, None] * v[..., 0] - s[:, None] * v[..., 1]
            ry = s[:, None] * v[..., 0] + c[:, None] * v[..., 1]
            return np.stack([rx, ry, v[..., 2]], axis=-1)

        cam_c = rot_batch(cam_shifted[:, None, :])[:, 0, :]
        rays_c = rot_batch(rays)
        vel_c = rot_batch(vel_in[:, None, :])[:, 0, :]
        t_shifted = t_all - est_dt[:, None]

        # True bounce position & time offset in the JITTERED frame (what the solver/net sees!)
        true_bx = -(cos_j * est_dx - sin_j * est_dy)
        true_by = -(sin_j * est_dx + cos_j * est_dy)
        true_dt_b = -est_dt

        # Pack chronologically ordered valid tokens per sample
        for b in range(bsz):
            v_idx = np.flatnonzero(valid_all[b])
            if len(v_idx) < 4:
                continue
            order = v_idx[np.argsort(t_shifted[b, v_idx])]
            feats, length = pack_features(
                cam_c[b],
                rays_c[b, order],
                t_shifted[b, order],
                post_flag[b, order],
                bool(is_serve[b]),
            )
            all_features[written] = feats
            all_lengths[written] = length
            all_spin_rps[written] = spin_rps[b]
            all_vel_in[written] = vel_c[b]
            all_bounce_off[written] = [true_bx[b], true_by[b], true_dt_b[b]]
            all_is_serve[written] = is_serve[b]
            all_cam_type[written] = 1 if is_pro[b] else 0
            written += 1
            if written >= n_samples:
                break

    return dict(
        features=all_features,
        lengths=all_lengths,
        spin_rps=all_spin_rps,
        vel_in=all_vel_in,
        bounce_off=all_bounce_off,
        is_serve=all_is_serve,
        cam_type=all_cam_type,
    )


def save_dataset(path: Path, data: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_dataset(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _check_physics_consistency() -> float:
    """Sanity check that ``_batch_integrate_rh`` matches ``physics.simulate_with_bounce_world``."""
    from experiments.spin_dl.physics import simulate_with_bounce_world

    pos0_w = np.array([70.0, 250.0, 25.0])
    vel0_w = np.array([15.0, -480.0, 120.0])
    spin_loc = np.array([35.0, 15.0, -20.0]) * RAD_PER_RPS
    t_pre = np.array([0.05, 0.15, 0.30])
    t_b = 0.40
    t_post = np.array([0.45, 0.55, 0.65])
    params = PhysicsParams()

    pts_pre_w, b_w, pts_post_w = simulate_with_bounce_world(
        pos0_w, vel0_w, spin_loc, t_pre, t_b, t_post, params=params, dt=0.002
    )
    # Forward-integrate to bounce to get exact bounce state
    p0_rh, v0_rh = world_to_rh(pos0_w), world_to_rh(vel0_w)
    w0_rh = spin_to_rh(spin_loc, v0_rh)
    p, v, w = p0_rh.copy(), v0_rh.copy(), w0_rh.copy()
    for _ in range(200):
        p, v, w = rk4_step(p, v, w, t_b / 200, params)
    # Now integrate backward from bounce using _batch_integrate_rh
    pb = dict(
        drag=np.array([params.drag]),
        magnus=np.array([params.magnus]),
        spin_decay=np.array([params.spin_decay]),
    )
    pts_back, _, _ = _batch_integrate_rh(
        p[None], v[None], w[None], np.array([-t_b]), (t_pre - t_b)[None], np.ones((1, 3), bool), pb
    )
    err = float(np.max(np.linalg.norm(rh_to_world(pts_back[0]) - pts_pre_w, axis=1)))
    return err


if __name__ == "__main__":
    import time

    err = _check_physics_consistency()
    print(f"Backward RK4 consistency max err: {err:.4f} cm")
    t0 = time.perf_counter()
    ds = generate_synthetic_dataset(80_000, seed=42)
    elapsed = time.perf_counter() - t0
    out_path = Path(__file__).resolve().parents[3] / "data" / "tools" / "spin_dl" / "sim_80k.npz"
    save_dataset(out_path, ds)
    print(
        f"Generated {len(ds['lengths'])} trajectories in {elapsed:.1f}s -> {out_path} "
        f"(mean len={ds['lengths'].mean():.1f}, serves={100 * ds['is_serve'].mean():.1f}%)"
    )
