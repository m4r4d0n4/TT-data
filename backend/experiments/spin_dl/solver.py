"""Bounce-anchored spin estimation in the canonical right-handed frame.

States are (xb, yb, dt_b, vx, vy, vz, top, roll, yaw) in cm, s and rad/s.
The neural initializer omits dt_b. Only the result converts spin to revolutions/s.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from . import physics as ph

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class CanonicalStroke:
    cam_pos: np.ndarray
    rays: np.ndarray
    dt: np.ndarray
    is_post: np.ndarray
    sigma_rad: float
    is_serve: bool = False


@dataclass(frozen=True)
class SolveResult:
    spin_rps: tuple[float, float, float]
    spin_std_rps: tuple[float, float, float]
    bounce_xy: tuple[float, float]
    dt_bounce: float
    vel_in: tuple[float, float, float]
    reproj_err_px: float
    converged: bool
    iters: int


def simulate_torch(
    state: torch.Tensor,
    dt: torch.Tensor,
    is_post: torch.Tensor,
    params: ph.PhysicsParams = ph.PhysicsParams(),
    *,
    steps: int = 8,
) -> torch.Tensor:
    """Differentiable RK4 flight from contact to each observation, in either direction.

    State shape (..., 9), times and mask (..., N), output (..., N, 3). The caller
    supplies the bounce partition, so gradients need no event-time root finding.
    """
    import torch

    if steps < 1:
        raise ValueError("steps must be positive")
    xy, tb, v, spin = state.split([2, 1, 3, 3], dim=-1)
    pos = torch.cat((xy, torch.full_like(tb, ph.BALL_RADIUS_CM)), dim=-1).unsqueeze(-2)
    speed = torch.linalg.vector_norm(v[..., :2], dim=-1, keepdim=True)
    fx, fy = (v[..., :2] / speed.clamp_min(1e-6)).unbind(-1)
    fx = torch.where(speed[..., 0] > 1e-6, fx, 0.0)
    fy = torch.where(speed[..., 0] > 1e-6, fy, 1.0)
    top, roll, yaw = spin.unbind(-1)
    w = torch.stack((fx * roll - fy * top, fy * roll + fx * top, yaw), dim=-1)

    vx, vy, vz = v.unbind(-1)
    wx, wy, _ = w.unbind(-1)
    radius = ph.BALL_RADIUS_CM
    slip = torch.stack((vx - radius * wy, vy + radius * wx), dim=-1)
    norm = torch.linalg.vector_norm(slip, dim=-1)
    limit = params.friction * (1 + params.restitution) * (-vz).clamp_min(0)
    scale = (limit / norm.clamp_min(1e-9)).clamp_max(ph.HOLLOW_ALPHA / (1 + ph.HOLLOW_ALPHA))
    jx, jy = (-slip * torch.where(norm > 1e-9, scale, 0.0).unsqueeze(-1)).unbind(-1)
    gain = 1 / (ph.HOLLOW_ALPHA * radius)
    v_out = torch.stack((vx + jx, vy + jy, -params.restitution * vz), dim=-1)
    w_out = torch.stack((wx + gain * jy, wy - gain * jx, (1 - params.yaw_damp) * yaw), dim=-1)
    v = torch.where(is_post[..., None], v_out.unsqueeze(-2), v.unsqueeze(-2))
    w = torch.where(is_post[..., None], w_out.unsqueeze(-2), w.unsqueeze(-2))

    h = ((dt.to(state) - tb) / steps).unsqueeze(-1)
    decay = torch.exp(-params.spin_decay * h)
    half_decay = decay.sqrt()
    gravity = state.new_tensor([0.0, 0.0, ph.GRAVITY_Z])

    def accel(velocity, omega):
        drag = params.drag * torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
        return gravity - drag * velocity + params.magnus * torch.linalg.cross(omega, velocity)

    for _ in range(steps):
        wm, we = w * half_decay, w * decay
        a1 = accel(v, w)
        v2 = v + 0.5 * h * a1
        a2 = accel(v2, wm)
        v3 = v + 0.5 * h * a2
        a3 = accel(v3, wm)
        v4 = v + h * a3
        a4 = accel(v4, we)
        pos = pos + h / 6 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        w = we
    return pos


def _initial_state(s: CanonicalStroke, params: ph.PhysicsParams) -> np.ndarray:
    """Linear ballistic seed: fit position and incoming velocity normal to each ray.

    Approximate horizontal drag at a typical speed and allow a 15% loss at
    impact. LM replaces both approximations with the full flight/contact law.
    """
    t = s.dt
    horizontal = np.where(s.is_post, 0.85, 1.0) * t * (1 - 0.5 * params.drag * 600 * t)
    vertical = np.where(s.is_post, -params.restitution, 1.0) * t
    projector = np.eye(3) - s.rays[:, :, None] * s.rays[:, None, :]
    coefficients = np.stack((horizontal, horizontal, vertical), axis=1)
    design = np.concatenate((projector[:, :, :2], projector * coefficients[:, None, :]), axis=2)
    offset = np.broadcast_to(s.cam_pos, s.rays.shape).astype(float)
    offset[:, 2] -= ph.BALL_RADIUS_CM + 0.5 * ph.GRAVITY_Z * t**2
    target = np.einsum("nij,nj->ni", projector, offset)
    seed = np.linalg.lstsq(design.reshape(-1, 5), target.ravel(), rcond=None)[0]
    return np.array([*seed[:2], 0, *seed[2:], 0, 0, 0])


def _residuals(
    s: CanonicalStroke, states: np.ndarray, params: ph.PhysicsParams, steps: int
) -> np.ndarray:
    """Batch all finite difference probes and all signed flight times together."""
    pos = np.column_stack((states[:, :2], np.full(len(states), ph.BALL_RADIUS_CM)))[:, None]
    v = states[:, 3:6]
    w = ph.spin_to_rh(states[:, 6:9], v)
    if states.shape[1] == 11:
        params = replace(params, friction=states[:, 9], restitution=states[:, 10])
    vo, wo = ph.bounce_rh(v, w, params)
    vel = np.where(s.is_post[:, None], vo[:, None], v[:, None])
    omega = np.where(s.is_post[:, None], wo[:, None], w[:, None])
    h = (s.dt - states[:, 2:3]) / steps
    for _ in range(steps):
        pos, vel, omega = ph.rk4_step(pos, vel, omega, h, params)
    d = pos - s.cam_pos
    return (d / np.linalg.norm(d, axis=-1, keepdims=True) - s.rays) / s.sigma_rad


# Scale the LM increments to comparable magnitudes (cm, seconds, cm/s, rad/s).
_SCALE = np.array([10, 10, 0.01, 100, 100, 100, 200, 200, 200, 0.06, 0.04])


def _linearize(
    s: CanonicalStroke,
    states: np.ndarray,
    params: ph.PhysicsParams,
    steps: int,
    *,
    coarse: bool = False,
):
    """Cauchy cost and IRLS normal equations for a batch of candidate states."""
    count, dim = states.shape
    scale = _SCALE[:dim]
    probes = np.vstack((np.zeros(dim), np.diag(scale * 1e-5)))
    batch = (states[:, None] + probes).reshape(-1, dim)
    residuals = _residuals(s, batch, params, steps).reshape(count, dim + 1, -1, 3)
    r = residuals[:, 0]
    squared = np.sum(r * r, axis=2)
    cost = 9 * np.log1p(squared / 9).sum(axis=1)
    # Start with a broader loss so detections far from the ballistic seed
    # still contribute. Always weight the three components of a ray together.
    width_sq = np.maximum(2 * np.median(squared, axis=1, keepdims=True), 9) if coarse else 9
    weights = 1 / (1 + squared / width_sq)
    jac = ((residuals[:, 1:] - r[:, None]) / 1e-5).reshape(count, dim, -1)
    weighted = jac * np.repeat(weights, 3, axis=1)[:, None]
    fisher = weighted @ jac.transpose(0, 2, 1)
    gradient = (weighted @ r.reshape(count, -1, 1))[..., 0]
    if dim == 11:
        prior = (states[:, 9:] - [params.friction, params.restitution]) / scale[9:]
        cost += np.sum(prior**2, axis=1)
        fisher[:, 9:, 9:] += np.eye(2)
        gradient[:, 9:] += prior
    return cost, fisher, gradient, np.median(np.sqrt(squared), axis=1)


def _cold_start(s, params, lower, upper):
    # Sliding and rolling can produce separate minima. Try zero spin and
    # zero contact slip, using cheap one-step flights for initialization only.
    states = np.tile(np.clip(_initial_state(s, params), lower[:9], upper[:9]), (2, 1))
    states[1, 6] = np.hypot(*states[1, 3:5]) / ph.BALL_RADIUS_CM
    for _ in range(3):
        _, fisher, gradient, _ = _linearize(s, states, params, 1, coarse=True)
        delta = np.linalg.solve(fisher + 20 * np.eye(9), gradient[..., None])[..., 0]
        states = np.clip(states - _SCALE[:9] * delta, lower[:9], upper[:9])
    squared = np.sum(_residuals(s, states, params, 2) ** 2, axis=2)
    return states[np.log1p(squared / 9).sum(axis=1).argmin()]


def _solve(
    s: CanonicalStroke,
    init_state: np.ndarray | None,
    params: ph.PhysicsParams,
    free_table_params: bool,
    max_iters: int,
) -> SolveResult:
    n = len(s.dt)
    if (
        s.cam_pos.shape != (3,)
        or s.rays.shape != (n, 3)
        or s.dt.shape != (n,)
        or s.is_post.shape != (n,)
        or s.is_post.dtype != bool
        or not np.isfinite(s.sigma_rad)
        or s.sigma_rad <= 0
        or not all(np.isfinite(a).all() for a in (s.cam_pos, s.rays, s.dt))
        or n < 5
        or not s.is_post.any()
        or s.is_post.all()
    ):
        raise ValueError("Expected finite rays and times on both sides of the bounce")
    before, after = s.dt[~s.is_post].max(), s.dt[s.is_post].min()
    if before > after:
        raise ValueError("Inconsistent bounce partition")
    if max_iters < 0:
        raise ValueError("max_iters must be non-negative")
    dim = 11 if free_table_params else 9
    scale = _SCALE[:dim]
    lower = np.array([-100, -100, before, -2000, 1, -1500, -1200, -1200, -1200, 0, 0])[:dim]
    upper = np.array([100, 100, after, 2000, 3000, -1, 1200, 1200, 1200, 1, 1])[:dim]
    if init_state is None:
        x = _cold_start(s, params, lower, upper)
    else:
        init = np.asarray(init_state, dtype=float)
        if init.shape != (8,) or not np.isfinite(init).all():
            raise ValueError("Expected eight finite neural predictions in cm, cm/s and rad/s")
        x = np.insert(init, 2, 0.0)
    if free_table_params:
        x = np.append(x, [params.friction, params.restitution])
    x = np.clip(x, lower, upper)
    steps = max(1, int(np.ceil(np.max(np.abs(s.dt)) / 0.10)))
    damping = 1e-3
    best_cost = np.inf
    converged = False
    for iteration in range(max_iters + 1):
        costs, fishers, gradients, medians = _linearize(s, x[None], params, steps)
        cost, median = costs[0], medians[0]
        if iteration == 0:
            initial_median = median
            if not np.isfinite(cost):
                raise ValueError("Invalid initial reprojection")
        if cost < best_cost:
            converged = best_cost - cost <= 1e-4 * max(cost, 1)
            fisher, gradient = fishers[0], gradients[0]
            best_cost, best_x = cost, x
            damping = max(1e-8, damping / 3)
            if init_state is None or median <= initial_median:
                chosen, error, information = x, median, fisher
        else:
            damping *= 10
        if iteration == max_iters or converged:
            break
        system = fisher + damping * np.diag(np.maximum(fisher.diagonal(), 1))
        delta = np.linalg.solve(system, gradient)
        x = np.clip(best_x - scale * delta, lower, upper)
        if np.max(np.abs((x - best_x) / scale)) < 1e-4:
            converged = True
            break

    covariance = np.linalg.inv(information + 1e-6 * np.eye(len(x)))
    std = np.sqrt(covariance.diagonal()[6:9]) * scale[6:9]
    return SolveResult(
        spin_rps=tuple(map(float, chosen[6:9] / (2 * np.pi))),
        spin_std_rps=tuple(map(float, std / (2 * np.pi))),
        bounce_xy=tuple(map(float, chosen[:2])),
        dt_bounce=float(chosen[2]),
        vel_in=tuple(map(float, chosen[3:6])),
        reproj_err_px=float(error * 1.5),
        converged=bool(converged and chosen is best_x),
        iters=iteration,
    )


def solve_physics(
    stroke: CanonicalStroke,
    *,
    params: ph.PhysicsParams = ph.PhysicsParams(),
    free_table_params: bool = False,
    max_iters: int = 15,
) -> SolveResult:
    """Robust LM with a ballistic cold start and optional Gaussian priors on (mu, e)."""
    return _solve(stroke, None, params, free_table_params, max_iters)


def solve_hybrid(
    stroke: CanonicalStroke,
    init_state: np.ndarray,
    *,
    params: ph.PhysicsParams = ph.PhysicsParams(),
    free_table_params: bool = False,
    max_iters: int = 6,
) -> SolveResult:
    """Refine (xb, yb, vx, vy, vz, top, roll, yaw), retaining a no-worse median."""
    return _solve(stroke, init_state, params, free_table_params, min(max_iters, 6))
