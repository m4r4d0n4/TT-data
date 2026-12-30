"""Vectorized 3D table-tennis flight + sliding/rolling table rebound physics.

TT-data world coordinates ``(x_w, y_w, z_w)`` are left-handed (x across table 0..152.5 cm,
y from far end 0 to near end 274 cm, z up from table surface). All vector physics here runs
in a right-handed frame ``(X, Y, Z) = (x_w, -y_w, z_w)`` so cross products obey the standard
right-hand rule with zero sign ambiguity.

Flight-frame spin components ``(w_top, w_roll, w_yaw)`` in rad/s:
- ``w_top > 0``: topspin (top surface moves forward; Magnus pushes down; bounce kicks forward).
- ``w_roll > 0``: corkscrew/roll around flight axis (top moves right of hitter; bounce kicks right).
- ``w_yaw > 0``: vertical-axis sidespin (CCW from above; Magnus curves left; no bounce slip).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY_Z = -981.0  # cm/s^2
BALL_RADIUS_CM = 2.0  # 40 mm ITTF ball
HOLLOW_ALPHA = 2.0 / 3.0  # I / (m * R^2) for thin hollow sphere
DEFAULT_DRAG = 0.00112  # 1/cm (C_D ~= 0.45 for 40mm, 2.7g)
DEFAULT_MAGNUS = 0.0050  # dimensionless (~C_L = 0.88 * R*w/v, matches spin.py LIFT*R)
DEFAULT_RESTITUTION = 0.86  # table normal restitution e
DEFAULT_FRICTION = 0.28  # table sliding friction mu
DEFAULT_YAW_DAMP = 0.05  # small vertical-axis spin loss on bounce
DEFAULT_SPIN_DECAY = 0.08  # 1/s gentle aerodynamic spin decay


@dataclass(frozen=True)
class PhysicsParams:
    drag: float = DEFAULT_DRAG
    magnus: float = DEFAULT_MAGNUS
    restitution: float = DEFAULT_RESTITUTION
    friction: float = DEFAULT_FRICTION
    yaw_damp: float = DEFAULT_YAW_DAMP
    spin_decay: float = DEFAULT_SPIN_DECAY


def world_to_rh(vec: np.ndarray) -> np.ndarray:
    """Convert TT-data left-handed world vector(s) to right-handed frame."""
    out = np.asarray(vec, dtype=float).copy()
    out[..., 1] *= -1.0
    return out


def rh_to_world(vec: np.ndarray) -> np.ndarray:
    """Convert right-handed vector(s) back to TT-data left-handed world frame."""
    return world_to_rh(vec)


def flight_basis_rh(vel_rh: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal right-handed basis ``(fwd, left, up)`` from horizontal velocity in RH frame."""
    v = np.asarray(vel_rh, dtype=float)
    horiz = np.hypot(v[..., 0], v[..., 1])
    safe = np.where(horiz > 1e-6, horiz, 1.0)
    fx = np.where(horiz > 1e-6, v[..., 0] / safe, 0.0)
    fy = np.where(horiz > 1e-6, v[..., 1] / safe, 1.0)
    zeros = np.zeros_like(fx)
    ones = np.ones_like(fx)
    fwd = np.stack([fx, fy, zeros], axis=-1)
    left = np.stack([-fy, fx, zeros], axis=-1)  # up x fwd = (-fy, fx, 0)
    up = np.stack([zeros, zeros, ones], axis=-1)
    return fwd, left, up


def spin_to_rh(spin_local: np.ndarray, vel_rh: np.ndarray) -> np.ndarray:
    """Convert ``(w_top, w_roll, w_yaw)`` (rad/s) to angular velocity vector in RH frame."""
    s = np.asarray(spin_local, dtype=float)
    fwd, left, up = flight_basis_rh(vel_rh)
    # Topspin (>0) has thumb along +left; roll (>0) has thumb along +fwd; yaw (>0) along +up.
    return s[..., 0:1] * left + s[..., 1:2] * fwd + s[..., 2:3] * up


def spin_from_rh(omega_rh: np.ndarray, vel_rh: np.ndarray) -> np.ndarray:
    """Project RH angular velocity ``omega_rh`` into ``(w_top, w_roll, w_yaw)`` (rad/s)."""
    w = np.asarray(omega_rh, dtype=float)
    fwd, left, up = flight_basis_rh(vel_rh)
    w_top = np.sum(w * left, axis=-1)
    w_roll = np.sum(w * fwd, axis=-1)
    w_yaw = np.sum(w * up, axis=-1)
    return np.stack([w_top, w_roll, w_yaw], axis=-1)


def accel_rh(vel_rh: np.ndarray, omega_rh: np.ndarray, params: PhysicsParams) -> np.ndarray:
    """3D ball acceleration (cm/s^2) in RH frame: gravity + quadratic drag + 3D Magnus."""
    speed = np.linalg.norm(vel_rh, axis=-1, keepdims=True)
    drag_a = -params.drag * speed * vel_rh
    magnus_a = params.magnus * np.cross(omega_rh, vel_rh)
    grav = np.zeros_like(vel_rh)
    grav[..., 2] = GRAVITY_Z
    return grav + drag_a + magnus_a


def rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    omega: np.ndarray,
    dt: float | np.ndarray,
    params: PhysicsParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single RK4 integration step for ``(pos, vel, omega)`` in RH coordinates."""
    dt_arr = np.asarray(dt, dtype=float)[..., None] if np.ndim(dt) > 0 else float(dt)
    decay = np.exp(-params.spin_decay * dt_arr)

    def deriv(v, w):
        return accel_rh(v, w, params)

    k1_v = deriv(vel, omega)
    k1_p = vel

    w_mid = omega * np.sqrt(decay)
    v2 = vel + 0.5 * dt_arr * k1_v
    k2_v = deriv(v2, w_mid)
    k2_p = v2

    v3 = vel + 0.5 * dt_arr * k2_v
    k3_v = deriv(v3, w_mid)
    k3_p = v3

    w_end = omega * decay
    v4 = vel + dt_arr * k3_v
    k4_v = deriv(v4, w_end)
    k4_p = v4

    new_pos = pos + (dt_arr / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
    new_vel = vel + (dt_arr / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return new_pos, new_vel, w_end


def bounce_rh(
    vel_rh: np.ndarray,
    omega_rh: np.ndarray,
    params: PhysicsParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Hollow-sphere table rebound with Coulomb sliding-to-rolling transition (RH frame).

    Assumes contact at the bottom of the ball ``r_c = (0, 0, -R)`` with horizontal table.
    Supports both single vectors ``(3,)`` and batches ``(..., 3)``.
    """
    v = np.asarray(vel_rh, dtype=float)
    w = np.asarray(omega_rh, dtype=float)
    r = BALL_RADIUS_CM
    e = params.restitution
    mu = params.friction

    vz_in = v[..., 2]
    # Normal impulse per unit mass (positive when ball hits downward: vz_in < 0)
    j_n = np.maximum(0.0, (1.0 + e) * (-vz_in))

    # Tangential velocity of bottom contact point: v_xy + (w x (0, 0, -R))_xy
    vc_x = v[..., 0] - r * w[..., 1]
    vc_y = v[..., 1] + r * w[..., 0]
    vc_norm = np.hypot(vc_x, vc_y)

    # Pure rolling impulse: -(alpha / (1 + alpha)) * v_c = -0.4 * v_c
    roll_factor = HOLLOW_ALPHA / (1.0 + HOLLOW_ALPHA)
    j_roll = roll_factor * vc_norm
    j_max = mu * j_n
    # Scale factor applied to (-vc_x, -vc_y)
    safe_vc = np.where(vc_norm > 1e-9, vc_norm, 1.0)
    scale = np.where(
        vc_norm <= 1e-9,
        0.0,
        np.where(j_roll <= j_max, roll_factor, j_max / safe_vc),
    )
    jt_x = -scale * vc_x
    jt_y = -scale * vc_y

    vx_out = v[..., 0] + jt_x
    vy_out = v[..., 1] + jt_y
    vz_out = -e * vz_in

    # Angular impulse: (1 / (alpha * R^2)) * (r_c x J_t) = (3 / (2*R)) * (J_ty, -J_tx, 0)
    spin_gain = 1.0 / (HOLLOW_ALPHA * r)
    wx_out = w[..., 0] + spin_gain * jt_y
    wy_out = w[..., 1] - spin_gain * jt_x
    wz_out = (1.0 - params.yaw_damp) * w[..., 2]

    return np.stack([vx_out, vy_out, vz_out], axis=-1), np.stack([wx_out, wy_out, wz_out], axis=-1)


def simulate_segment_rh(
    pos0: np.ndarray,
    vel0: np.ndarray,
    omega0: np.ndarray,
    times: np.ndarray,
    params: PhysicsParams,
    dt: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate free flight from ``t=0`` over sorted non-negative ``times``.

    Returns ``(positions_at_times, end_pos, end_vel, end_omega)`` in RH coordinates.
    """
    t = np.asarray(times, dtype=float)
    pos = np.asarray(pos0, dtype=float)
    vel = np.asarray(vel0, dtype=float)
    omega = np.asarray(omega0, dtype=float)
    if len(t) == 0:
        return np.empty((0, 3)), pos, vel, omega
    t_end = float(t[-1])
    if t_end <= 0.0:
        return np.broadcast_to(pos, (len(t), 3)).copy(), pos, vel, omega

    steps = max(1, int(np.ceil(t_end / dt)))
    step = t_end / steps
    grid = np.linspace(0.0, t_end, steps + 1)
    pts = np.empty((steps + 1, 3), dtype=float)
    pts[0] = pos
    for k in range(steps):
        pos, vel, omega = rk4_step(pos, vel, omega, step, params)
        pts[k + 1] = pos
    sampled = np.stack([np.interp(t, grid, pts[:, d]) for d in range(3)], axis=1)
    return sampled, pos, vel, omega


def simulate_with_bounce_world(
    pos0_w: np.ndarray,
    vel0_w: np.ndarray,
    spin_local: np.ndarray,
    times_pre: np.ndarray,
    t_bounce: float,
    times_post: np.ndarray,
    params: PhysicsParams = PhysicsParams(),
    dt: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate hit -> bounce at ``t_bounce`` -> post-bounce in TT-data world coordinates.

    ``times_pre`` are relative to hit (in ``[0, t_bounce]``);
    ``times_post`` are relative to hit (in ``[t_bounce, ...]``).
    Returns ``(pts_pre_w, bounce_pos_w, pts_post_w)``.
    """
    pos0 = world_to_rh(pos0_w)
    vel0 = world_to_rh(vel0_w)
    omega0 = spin_to_rh(spin_local, vel0)

    t_pre = np.asarray(times_pre, dtype=float)
    pre_query = np.r_[t_pre, t_bounce] if len(t_pre) else np.array([t_bounce], dtype=float)
    order = np.argsort(pre_query)
    pts_sorted, pos_b, vel_b, omega_b = simulate_segment_rh(
        pos0, vel0, omega0, pre_query[order], params, dt=dt
    )
    pts_pre_all = np.empty_like(pts_sorted)
    pts_pre_all[order] = pts_sorted
    pts_pre_rh = pts_pre_all[:-1]

    vel_after, omega_after = bounce_rh(vel_b, omega_b, params)
    # Ball center bounces at z = BALL_RADIUS_CM; keep continuous x, y and enforce z on surface
    pos_after = pos_b.copy()

    t_post = np.asarray(times_post, dtype=float)
    if len(t_post):
        pts_post_rh, _, _, _ = simulate_segment_rh(
            pos_after, vel_after, omega_after, t_post - t_bounce, params, dt=dt
        )
    else:
        pts_post_rh = np.empty((0, 3))

    return rh_to_world(pts_pre_rh), rh_to_world(pos_b), rh_to_world(pts_post_rh)
