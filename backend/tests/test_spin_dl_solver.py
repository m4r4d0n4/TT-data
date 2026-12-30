"""Synthetic 30 Hz strokes generated independently with the world-frame simulator."""

from time import perf_counter

import numpy as np
import pytest

from experiments.spin_dl import physics as ph
from experiments.spin_dl.solver import CanonicalStroke, simulate_torch, solve_hybrid, solve_physics

DT = (np.arange(-9, 6) + 0.5) / 30
SIGMA = 1.5 / 1400


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _reference(top, yaw, tb=0.006, params=ph.PhysicsParams()):
    vel = np.array([24.0, 625.0, -290.0 if top > 0 else -125.0])
    spin = 2 * np.pi * np.array([top, 10.0, yaw])
    pos = np.array([2.0, -3.0, ph.BALL_RADIUS_CM])
    state = np.r_[pos[:2], tb, vel, spin]
    # Obtain the hit state, including rotation of the local basis before contact.
    omega = ph.spin_to_rh(spin, vel)
    for _ in range(100):
        pos, vel, omega = ph.rk4_step(pos, vel, omega, (DT[0] - tb) / 100, params)
    pre, bounce, post = ph.simulate_with_bounce_world(
        ph.rh_to_world(pos),
        ph.rh_to_world(vel),
        ph.spin_from_rh(omega, vel),
        DT[DT < 0] - DT[0],
        tb - DT[0],
        DT[DT > 0] - DT[0],
        params,
    )
    np.testing.assert_allclose(bounce, [2, 3, ph.BALL_RADIUS_CM], atol=1e-5)
    return state, ph.world_to_rh(np.vstack([pre, post]))


def _stroke(top, yaw, *, outliers=0, camera=(200, 550, 260)):
    state, points = _reference(top, yaw)
    cam = np.array(camera, dtype=float)
    noise = np.random.default_rng(2).normal(scale=SIGMA, size=points.shape)
    if outliers:
        noise[3] += [0.020, -0.010, -0.015]
    rays = _unit(_unit(points - cam) + noise)
    if outliers == 2:
        rays[11] = _unit(rays[11] + [-0.020, 0.012, -0.010])
    return CanonicalStroke(cam, rays, DT, DT > 0, SIGMA), np.delete(state, 2)


def test_torch_reverses_world_flight_and_differentiates_both_contact_regimes():
    torch = pytest.importorskip("torch")
    params = ph.PhysicsParams(restitution=0.83, friction=0.25, spin_decay=0.12)
    cases = [_reference(40, 25, params=params), _reference(-35, -25, params=params)]
    states = torch.tensor(np.stack([s for s, _ in cases]), requires_grad=True)
    times = torch.from_numpy(DT)

    def simulate(x):
        return simulate_torch(x, times, times > 0, params)

    predicted = simulate(states).detach().numpy()
    expected = np.stack([points for _, points in cases])
    max_error = np.linalg.norm(predicted - expected, axis=-1).max()
    print(f"max RK4 error {max_error:.5f} cm")
    assert max_error < 0.05
    assert torch.autograd.gradcheck(simulate, (states,), fast_mode=True)


@pytest.mark.parametrize("top", [40, -35])
@pytest.mark.parametrize("yaw", [25, -25])
@pytest.mark.parametrize(
    "outliers,camera", [(0, (200, 550, 260)), (1, (200, 550, 260)), (2, (300, -250, 200))]
)
def test_spin_sign_and_accuracy(top, yaw, outliers, camera):
    stroke, _ = _stroke(top, yaw, outliers=outliers, camera=camera)
    result = solve_physics(stroke)
    assert result.converged
    recovered = np.array(result.spin_rps)[[0, 2]]
    error = np.abs(recovered - [top, yaw])
    print(f"top={top}, yaw={yaw}, outliers={outliers}, absolute errors {error} rps")
    assert (error < 10).all()
    np.testing.assert_array_equal(np.sign(recovered), np.sign([top, yaw]))
    assert np.all(np.isfinite(result.spin_std_rps))
    assert np.all(np.array(result.spin_std_rps) > 0)
    assert result.reproj_err_px < 3
    assert abs(result.dt_bounce - 0.006) < 0.01
    np.testing.assert_allclose(result.bounce_xy, (2, -3), atol=4)


def test_free_table_parameters_marginalize_uncertainty():
    stroke, _ = _stroke(-35, 25, outliers=1, camera=(190, -550, 260))
    fixed = solve_physics(stroke)
    free = solve_physics(stroke, free_table_params=True)
    assert free.converged
    assert abs(free.spin_rps[0] + 35) < 10
    assert abs(free.spin_rps[2] - 25) < 10
    assert free.spin_std_rps[0] > fixed.spin_std_rps[0]


@pytest.mark.parametrize("top,yaw", [(40, 25), (-35, -25)])
def test_hybrid_refines_noisy_prediction(top, yaw):
    stroke, state = _stroke(top, yaw, outliers=1)
    init = state + [1, -2, 12, -35, 15, -60, 40, 55]
    before = solve_hybrid(stroke, init_state=init, max_iters=0)
    result = solve_hybrid(stroke, init_state=init)
    print(f"hybrid {result.iters} iterations: {before.reproj_err_px} -> {result.reproj_err_px} px")
    assert result.converged and 1 <= result.iters <= 6
    assert result.reproj_err_px < before.reproj_err_px
    assert result.reproj_err_px < 3
    np.testing.assert_allclose(result.spin_rps, [top, 10, yaw], atol=10)


def test_hybrid_keeps_initial_prediction_when_median_would_increase():
    state, points = _reference(40, 25, tb=0.0)
    cam = np.array([200.0, 550.0, 260.0])
    rays = _unit(points - cam)
    # A biased minority pulls the robust optimum away from the accurate majority.
    rays[::3, 0] += 2 * SIGMA
    stroke = CanonicalStroke(cam, _unit(rays), DT, DT > 0, SIGMA)
    init = np.delete(state, 2)
    before = solve_hybrid(stroke, init, max_iters=0)
    result = solve_hybrid(stroke, init)
    assert result.iters > 0
    assert result.reproj_err_px <= before.reproj_err_px
    assert result.spin_rps == before.spin_rps


def test_mean_solver_latency():
    samples = [_stroke(40, 25), _stroke(-35, -25, outliers=1)]
    for name, solve in [
        ("physics", lambda s, x: solve_physics(s)),
        ("hybrid", lambda s, x: solve_hybrid(s, x)),
    ]:
        start = perf_counter()
        for stroke, state in samples * 5:
            solve(stroke, state)
        mean_ms = (perf_counter() - start) * 1000 / 10
        print(f"{name} {mean_ms:.2f} ms/stroke")
        # Leave headroom for shared CPU runners while guarding against large regressions.
        assert mean_ms < 100
