"""Bounce-anchored 3D spin estimation (Physics v2 + optional BiGRU warm-start).

Pure NumPy by default (runs on both CPU and GPU installations). When PyTorch and the
trained ``bigru_best.pt`` checkpoint are available under ``data/tools/spin_dl/``, a single
batched forward pass warm-starts the Cauchy Levenberg-Marquardt solver (Hybrid mode).
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

GRAVITY_Z = -981.0
BALL_RADIUS_CM = 2.0
HOLLOW_ALPHA = 2.0 / 3.0
DEFAULT_DRAG = 0.00112
DEFAULT_MAGNUS = 0.0050
DEFAULT_RESTITUTION = 0.86
DEFAULT_FRICTION = 0.28
DEFAULT_YAW_DAMP = 0.05
DEFAULT_SPIN_DECAY = 0.08
RAD_PER_RPS = 2.0 * math.pi

MAX_SEQ_LEN = 32
FEATURE_DIM = 10
Z_THRESH = 1.2
MIN_SPIN_RPS = 5.0
MAX_REPROJ_PX = 4.0

_SCALE = np.array([10, 10, 0.01, 100, 100, 100, 200, 200, 200, 0.06, 0.04], dtype=float)
_model_lock = threading.Lock()
# Single-entry bounded cache: (weights_path, (mtime_ns, size), model_or_None)
_model_entry: tuple[Path, tuple[int, int], object | None] | None = None
_torch_missing = False


@dataclass(frozen=True)
class PhysicsParams:
    drag: float = DEFAULT_DRAG
    magnus: float = DEFAULT_MAGNUS
    restitution: float = DEFAULT_RESTITUTION
    friction: float = DEFAULT_FRICTION
    yaw_damp: float = DEFAULT_YAW_DAMP
    spin_decay: float = DEFAULT_SPIN_DECAY


@dataclass(frozen=True)
class CanonicalStroke:
    cam_pos: np.ndarray  # (3,) canonical RH optical center (cm)
    rays: np.ndarray  # (N, 3) canonical RH unit rays
    dt: np.ndarray  # (N,) seconds relative to estimated bounce
    is_post: np.ndarray  # (N,) bool
    sigma_rad: float
    is_serve: bool = False


@dataclass(frozen=True)
class SolveResult:
    spin_rps: tuple[float, float, float]
    spin_std_rps: tuple[float, float, float]
    reproj_err_px: float
    converged: bool


def world_to_rh(vec: np.ndarray) -> np.ndarray:
    """Convert TT-data left-handed world vector(s) to right-handed coordinates."""
    out = np.asarray(vec, dtype=float).copy()
    out[..., 1] *= -1.0
    return out


def canonicalize_rays(
    cam_pos_rh: np.ndarray,
    rays_rh: np.ndarray,
    bounce_xy_rh: np.ndarray,
    flight_xy_rh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift to ``bounce_xy_rh`` and rotate around ``+Z`` so horizontal flight goes ``+Y``."""
    phi = math.atan2(float(flight_xy_rh[1]), float(flight_xy_rh[0]))
    ang = math.pi / 2.0 - phi
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    shift = np.array([bounce_xy_rh[0], bounce_xy_rh[1], 0.0], dtype=float)
    cam_c = (cam_pos_rh - shift) @ rot.T
    rays_c = rays_rh @ rot.T
    rays_c = rays_c / np.maximum(np.linalg.norm(rays_c, axis=-1, keepdims=True), 1e-9)
    return cam_c, rays_c


def _spin_to_rh(spin_local: np.ndarray, vel_rh: np.ndarray) -> np.ndarray:
    horiz = np.hypot(vel_rh[..., 0], vel_rh[..., 1])
    safe = np.where(horiz > 1e-6, horiz, 1.0)
    fx = np.where(horiz > 1e-6, vel_rh[..., 0] / safe, 0.0)
    fy = np.where(horiz > 1e-6, vel_rh[..., 1] / safe, 1.0)
    zeros = np.zeros_like(fx)
    ones = np.ones_like(fx)
    fwd = np.stack([fx, fy, zeros], axis=-1)
    left = np.stack([-fy, fx, zeros], axis=-1)
    up = np.stack([zeros, zeros, ones], axis=-1)
    return spin_local[..., 0:1] * left + spin_local[..., 1:2] * fwd + spin_local[..., 2:3] * up


def _accel_rh(vel: np.ndarray, omega: np.ndarray, params: PhysicsParams) -> np.ndarray:
    speed = np.linalg.norm(vel, axis=-1, keepdims=True)
    drag_a = -params.drag * speed * vel
    magnus_a = params.magnus * np.cross(omega, vel)
    grav = np.zeros_like(vel)
    grav[..., 2] = GRAVITY_Z
    return grav + drag_a + magnus_a


def _rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    omega: np.ndarray,
    dt: np.ndarray,
    params: PhysicsParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dt_arr = dt[..., None]
    decay = np.exp(-params.spin_decay * dt_arr)
    half = np.sqrt(decay)
    k1_v = _accel_rh(vel, omega, params)
    v2 = vel + 0.5 * dt_arr * k1_v
    k2_v = _accel_rh(v2, omega * half, params)
    v3 = vel + 0.5 * dt_arr * k2_v
    k3_v = _accel_rh(v3, omega * half, params)
    w_end = omega * decay
    v4 = vel + dt_arr * k3_v
    k4_v = _accel_rh(v4, w_end, params)
    new_pos = pos + (dt_arr / 6.0) * (vel + 2.0 * v2 + 2.0 * v3 + v4)
    new_vel = vel + (dt_arr / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return new_pos, new_vel, w_end


def _bounce_rh(
    vel: np.ndarray, omega: np.ndarray, params: PhysicsParams
) -> tuple[np.ndarray, np.ndarray]:
    r = BALL_RADIUS_CM
    vz_in = vel[..., 2]
    j_n = np.maximum(0.0, (1.0 + params.restitution) * (-vz_in))
    vc_x = vel[..., 0] - r * omega[..., 1]
    vc_y = vel[..., 1] + r * omega[..., 0]
    vc_norm = np.hypot(vc_x, vc_y)
    roll_f = HOLLOW_ALPHA / (1.0 + HOLLOW_ALPHA)
    safe = np.where(vc_norm > 1e-9, vc_norm, 1.0)
    scale = np.where(
        vc_norm <= 1e-9,
        0.0,
        np.where(roll_f * vc_norm <= params.friction * j_n, roll_f, params.friction * j_n / safe),
    )
    jt_x = -scale * vc_x
    jt_y = -scale * vc_y
    v_out = np.stack([vel[..., 0] + jt_x, vel[..., 1] + jt_y, -params.restitution * vz_in], axis=-1)
    gain = 1.0 / (HOLLOW_ALPHA * r)
    w_out = np.stack(
        [
            omega[..., 0] + gain * jt_y,
            omega[..., 1] - gain * jt_x,
            (1.0 - params.yaw_damp) * omega[..., 2],
        ],
        axis=-1,
    )
    return v_out, w_out


def _initial_state(s: CanonicalStroke, params: PhysicsParams) -> np.ndarray:
    t = s.dt
    horiz = np.where(s.is_post, 0.85, 1.0) * t * (1 - 0.5 * params.drag * 600 * t)
    vert = np.where(s.is_post, -params.restitution, 1.0) * t
    proj = np.eye(3) - s.rays[:, :, None] * s.rays[:, None, :]
    coeffs = np.stack((horiz, horiz, vert), axis=1)
    design = np.concatenate((proj[:, :, :2], proj * coeffs[:, None, :]), axis=2)
    offset = np.broadcast_to(s.cam_pos, s.rays.shape).astype(float).copy()
    offset[:, 2] -= BALL_RADIUS_CM + 0.5 * GRAVITY_Z * t**2
    target = np.einsum("nij,nj->ni", proj, offset)
    seed = np.linalg.lstsq(design.reshape(-1, 5), target.ravel(), rcond=None)[0]
    return np.array([*seed[:2], 0.0, *seed[2:], 0.0, 0.0, 0.0])


def _residuals(
    s: CanonicalStroke, states: np.ndarray, params: PhysicsParams, steps: int
) -> np.ndarray:
    pos = np.column_stack((states[:, :2], np.full(len(states), BALL_RADIUS_CM)))[:, None]
    v = states[:, 3:6]
    w = _spin_to_rh(states[:, 6:9], v)
    if states.shape[1] == 11:
        params = replace(params, friction=states[:, 9], restitution=states[:, 10])
    vo, wo = _bounce_rh(v, w, params)
    vel = np.where(s.is_post[:, None], vo[:, None], v[:, None])
    omega = np.where(s.is_post[:, None], wo[:, None], w[:, None])
    h = (s.dt - states[:, 2:3]) / steps
    for _ in range(steps):
        pos, vel, omega = _rk4_step(pos, vel, omega, h, params)
    d = pos - s.cam_pos
    return (d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9) - s.rays) / s.sigma_rad


def _linearize(
    s: CanonicalStroke,
    states: np.ndarray,
    params: PhysicsParams,
    steps: int,
    *,
    coarse: bool = False,
):
    count, dim = states.shape
    scale = _SCALE[:dim]
    probes = np.vstack((np.zeros(dim), np.diag(scale * 1e-5)))
    batch = (states[:, None] + probes).reshape(-1, dim)
    res = _residuals(s, batch, params, steps).reshape(count, dim + 1, -1, 3)
    r = res[:, 0]
    sq = np.sum(r * r, axis=2)
    cost = 9 * np.log1p(sq / 9).sum(axis=1)
    width_sq = np.maximum(2 * np.median(sq, axis=1, keepdims=True), 9) if coarse else 9
    weights = 1 / (1 + sq / width_sq)
    jac = ((res[:, 1:] - r[:, None]) / 1e-5).reshape(count, dim, -1)
    weighted = jac * np.repeat(weights, 3, axis=1)[:, None]
    fisher = weighted @ jac.transpose(0, 2, 1)
    gradient = (weighted @ r.reshape(count, -1, 1))[..., 0]
    if dim == 11:
        prior = (states[:, 9:] - [params.friction, params.restitution]) / scale[9:]
        cost += np.sum(prior**2, axis=1)
        fisher[:, 9:, 9:] += np.eye(2)
        gradient[:, 9:] += prior
    return cost, fisher, gradient, np.median(np.sqrt(sq), axis=1)


def _cold_start(s: CanonicalStroke, params: PhysicsParams, lower, upper) -> np.ndarray:
    states = np.tile(np.clip(_initial_state(s, params), lower[:9], upper[:9]), (2, 1))
    states[1, 6] = np.hypot(*states[1, 3:5]) / BALL_RADIUS_CM
    for _ in range(3):
        _, fisher, gradient, _ = _linearize(s, states, params, 1, coarse=True)
        delta = np.linalg.solve(fisher + 20 * np.eye(9), gradient[..., None])[..., 0]
        states = np.clip(states - _SCALE[:9] * delta, lower[:9], upper[:9])
    sq = np.sum(_residuals(s, states, params, 2) ** 2, axis=2)
    return states[np.log1p(sq / 9).sum(axis=1).argmin()]


def solve(
    s: CanonicalStroke,
    init_state: np.ndarray | None = None,
    *,
    params: PhysicsParams = PhysicsParams(),
    free_table_params: bool = True,
    max_iters: int | None = None,
) -> SolveResult:
    """Estimate bounce-anchored 3D spin and uncertainty via Cauchy Levenberg-Marquardt."""
    n = len(s.dt)
    if (
        n < 5
        or not s.is_post.any()
        or s.is_post.all()
        or not np.isfinite(s.sigma_rad)
        or s.sigma_rad <= 0
        or not all(np.isfinite(a).all() for a in (s.cam_pos, s.rays, s.dt))
    ):
        raise ValueError("Expected >=5 finite rays spanning both sides of the bounce")
    before, after = float(s.dt[~s.is_post].max()), float(s.dt[s.is_post].min())
    if before > after:
        raise ValueError("Inconsistent bounce partition")

    iters = (6 if init_state is not None else 15) if max_iters is None else max_iters
    dim = 11 if free_table_params else 9
    scale = _SCALE[:dim]
    lower = np.array([-100, -100, before, -2000, 1, -1500, -1200, -1200, -1200, 0, 0])[:dim]
    upper = np.array([100, 100, after, 2000, 3000, -1, 1200, 1200, 1200, 1, 1])[:dim]

    if init_state is None:
        x = _cold_start(s, params, lower, upper)
    else:
        init = np.asarray(init_state, dtype=float)
        if init.shape != (8,) or not np.isfinite(init).all():
            raise ValueError("Expected 8 finite neural init values")
        x = np.insert(init, 2, 0.0)
    if free_table_params:
        x = np.append(x, [params.friction, params.restitution])
    x = np.clip(x, lower, upper)

    steps = max(1, int(np.ceil(np.max(np.abs(s.dt)) / 0.10)))
    damping = 1e-3
    best_cost = np.inf
    converged = False
    chosen = x
    error = np.inf
    information = np.eye(dim)
    best_x = x
    initial_median = np.inf

    for it in range(iters + 1):
        costs, fishers, gradients, medians = _linearize(s, x[None], params, steps)
        cost, median = float(costs[0]), float(medians[0])
        if it == 0:
            initial_median = median
            if not np.isfinite(cost):
                raise ValueError("Invalid initial reprojection")
        if cost < best_cost:
            converged = best_cost - cost <= 1e-4 * max(cost, 1.0)
            fisher, gradient = fishers[0], gradients[0]
            best_cost, best_x = cost, x
            damping = max(1e-8, damping / 3.0)
            if init_state is None or median <= initial_median:
                chosen, error, information = x, median, fisher
        else:
            damping *= 10.0
        if it == iters or converged:
            break
        system = fisher + damping * np.diag(np.maximum(fisher.diagonal(), 1.0))
        try:
            delta = np.linalg.solve(system, gradient)
        except np.linalg.LinAlgError:
            break
        x = np.clip(best_x - scale * delta, lower, upper)
        if np.max(np.abs((x - best_x) / scale)) < 1e-4:
            converged = True
            break

    cov = np.linalg.pinv(information + 1e-6 * np.eye(dim))
    std = np.sqrt(np.maximum(0.0, cov.diagonal()[6:9])) * scale[6:9]
    return SolveResult(
        spin_rps=tuple(map(float, chosen[6:9] / RAD_PER_RPS)),
        spin_std_rps=tuple(map(float, std / RAD_PER_RPS)),
        reproj_err_px=float(error * 1.5),
        converged=bool(converged and chosen is best_x),
    )


def _pack_features(s: CanonicalStroke) -> np.ndarray:
    rays, dt, is_post = s.rays, s.dt, s.is_post
    order = np.argsort(dt)
    rays, dt, is_post = rays[order], dt[order], is_post[order]
    n = len(dt)
    if n > MAX_SEQ_LEN:
        keep = np.argsort(np.abs(dt))[:MAX_SEQ_LEN]
        keep.sort()
        rays, dt, is_post = rays[keep], dt[keep], is_post[keep]
        n = MAX_SEQ_LEN
    feats = np.zeros((MAX_SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    feats[:n, 0:3] = rays.astype(np.float32)
    feats[:n, 3:6] = (s.cam_pos / 500.0).astype(np.float32)
    feats[:n, 6] = dt.astype(np.float32)
    feats[:n, 7] = is_post.astype(np.float32)
    feats[:n, 8] = 1.0 if s.is_serve else 0.0
    feats[:n, 9] = 1.0
    return feats


def _load_bigru(weights_path: Path):
    """Lazily load optional SpinBiGRU checkpoint; caches both hits and failures (single entry)."""
    global _model_entry, _torch_missing
    if _torch_missing:
        return None
    try:
        st = weights_path.stat()
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    with _model_lock:
        if (
            _model_entry is not None
            and _model_entry[0] == weights_path
            and _model_entry[1] == stamp
        ):
            return _model_entry[2]
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        _torch_missing = True
        return None

    class _Pool(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.score_pre = nn.Linear(dim, 1)
            self.score_post = nn.Linear(dim, 1)

        def _pool(self, h, mask, scorer):
            logits = scorer(h).squeeze(-1).masked_fill(~mask, -1e4)
            w = torch.softmax(logits, dim=-1) * mask.float()
            return torch.sum(h * (w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).unsqueeze(-1), 1)

        def forward(self, h, valid, is_post):
            hp = self._pool(h, valid & (~is_post), self.score_pre)
            hq = self._pool(h, valid & is_post, self.score_post)
            return torch.cat([hp, hq, hq - hp], dim=-1)

    class _Heads(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(0.05),
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            self.spin_mean = nn.Linear(128, 3)
            self.spin_log_std = nn.Linear(128, 3)
            self.vel_in = nn.Linear(128, 3)
            self.bounce_off = nn.Linear(128, 3)
            self.top_logits = nn.Linear(128, 3)
            self.yaw_logits = nn.Linear(128, 3)

        def forward(self, z):
            h = self.trunk(z)
            return (
                self.bounce_off(h) * h.new_tensor((20.0, 20.0, 0.05)),
                self.vel_in(h) * 500.0,
                self.spin_mean(h) * 50.0,
            )

    class _SpinBiGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Sequential(nn.Linear(FEATURE_DIM, 64), nn.LayerNorm(64), nn.SiLU())
            self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True, bidirectional=True)
            self.pool = _Pool(128)
            self.heads = _Heads(384)

        def forward(self, x):
            valid, is_post = x[..., 9] > 0.5, x[..., 7] > 0.5
            h, _ = self.gru(self.embed(x) * valid.unsqueeze(-1).float())
            return self.heads(self.pool(h, valid, is_post))

    net = None
    try:
        blob = torch.load(weights_path, map_location="cpu", weights_only=True)
        if isinstance(blob, dict) and blob.get("arch") == "bigru":
            loaded = _SpinBiGRU()
            loaded.load_state_dict(blob["state_dict"])
            loaded.eval()
            net = loaded
    except Exception:  # noqa: BLE001
        logger.warning("Could not load optional spin BiGRU checkpoint %s", weights_path)

    with _model_lock:
        _model_entry = (weights_path, stamp, net)
    return net


def has_model(weights_path: Path | None) -> bool:
    """Whether the optional BiGRU warm-start model is actually loaded and usable."""
    return weights_path is not None and _load_bigru(weights_path) is not None


def _predict_inits(
    strokes: list[CanonicalStroke], weights_path: Path | None
) -> list[np.ndarray | None]:
    if not strokes or weights_path is None:
        return [None] * len(strokes)
    net = _load_bigru(weights_path)
    if net is None:
        return [None] * len(strokes)
    import torch

    feats = np.stack([_pack_features(s) for s in strokes], axis=0)
    with torch.no_grad():
        bounce_off, vel_in, spin_rps = net(torch.from_numpy(feats))
    bo = bounce_off.numpy()
    vi = vel_in.numpy()
    sp = spin_rps.numpy() * RAD_PER_RPS
    return [
        np.array([bo[i, 0], bo[i, 1], vi[i, 0], vi[i, 1], vi[i, 2], sp[i, 0], sp[i, 1], sp[i, 2]])
        for i in range(len(strokes))
    ]


def classify(res: SolveResult) -> str | None:
    """Convert a 3D solve into ``'top'``, ``'back'``, or None if uncertain/flat/poorly fit."""
    if not np.isfinite(res.reproj_err_px) or res.reproj_err_px > MAX_REPROJ_PX:
        return None
    mag = abs(res.spin_rps[0])
    z = mag / max(res.spin_std_rps[0], 1.0)
    if mag < MIN_SPIN_RPS or z < Z_THRESH:
        return None
    return "top" if res.spin_rps[0] > 0 else "back"


def estimate_many(
    strokes: list[CanonicalStroke],
    *,
    weights_path: Path | None = None,
) -> list[str | None]:
    """Estimate ``'top' | 'back' | None`` for a batch of bounce-anchored canonical strokes."""
    inits = _predict_inits(strokes, weights_path)
    results: list[str | None] = []
    for stroke, init in zip(strokes, inits, strict=True):
        try:
            res = solve(stroke, init_state=init, free_table_params=True)
            results.append(classify(res))
        except ValueError:
            results.append(None)
    return results
