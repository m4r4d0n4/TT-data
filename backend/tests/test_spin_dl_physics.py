"""Unit tests for the 3D table-tennis flight + table rebound physics engine."""

import numpy as np
import pytest

from experiments.spin_dl import physics


def test_world_rh_roundtrip_and_flight_basis_is_right_handed():
    v_world = np.array([120.0, -450.0, -80.0])
    v_rh = physics.world_to_rh(v_world)
    assert np.allclose(physics.rh_to_world(v_rh), v_world)
    fwd, left, up = physics.flight_basis_rh(v_rh)
    basis = np.stack([fwd, left, up], axis=1)
    assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-9)
    assert np.linalg.det(basis) == pytest.approx(1.0, abs=1e-9)
    # Round-trip local spin <-> RH angular velocity
    s = np.array([250.0, -120.0, 80.0])
    assert np.allclose(physics.spin_from_rh(physics.spin_to_rh(s, v_rh), v_rh), s, atol=1e-9)


def test_magnus_signs_for_topspin_backspin_and_yaw():
    params = physics.PhysicsParams(drag=0.0)
    vel = np.array([0.0, 500.0, 0.0])  # flying along +Y in RH frame
    fwd, left, up = physics.flight_basis_rh(vel)

    a_flat = physics.accel_rh(vel, np.zeros(3), params)
    a_top = physics.accel_rh(vel, physics.spin_to_rh(np.array([300.0, 0.0, 0.0]), vel), params)
    a_back = physics.accel_rh(vel, physics.spin_to_rh(np.array([-300.0, 0.0, 0.0]), vel), params)
    a_yaw = physics.accel_rh(vel, physics.spin_to_rh(np.array([0.0, 0.0, 300.0]), vel), params)

    # Topspin pushes down (-Z), backspin lifts up (+Z), positive yaw curves left (+left)
    assert a_top[2] < a_flat[2] < a_back[2]
    assert np.dot(a_yaw - a_flat, left) > 0.0
    assert abs(np.dot(a_yaw - a_flat, up)) < 1e-9


def test_table_bounce_accelerates_heavy_topspin_and_brakes_backspin():
    params = physics.PhysicsParams(restitution=0.86, friction=0.30)
    # Slow/medium shot (push/serve): flat rolls while backspin slides -> strict ordering
    vel_in = np.array([0.0, 250.0, -250.0])  # +Y forward, downward into table

    v_top, _ = physics.bounce_rh(
        vel_in, physics.spin_to_rh(np.array([300.0, 0.0, 0.0]), vel_in), params
    )
    v_flat, _ = physics.bounce_rh(vel_in, np.zeros(3), params)
    v_back, _ = physics.bounce_rh(
        vel_in, physics.spin_to_rh(np.array([-300.0, 0.0, 0.0]), vel_in), params
    )

    # Normal restitution holds regardless of spin
    for v_out in (v_top, v_flat, v_back):
        assert v_out[2] == pytest.approx(-params.restitution * vel_in[2])
    # Heavy topspin (R*w = 600 > 250) accelerates forward; backspin brakes most strongly
    assert v_top[1] > vel_in[1]
    assert v_back[1] < v_flat[1] < v_top[1]


def test_bounce_rolling_condition_and_lateral_roll_vs_pure_yaw():
    params = physics.PhysicsParams(restitution=0.86, friction=0.35)
    # Slow drop with topspin easily enters rolling regime -> zero contact slip after bounce
    vel_in = np.array([0.0, 200.0, -300.0])
    w_in = physics.spin_to_rh(np.array([150.0, 0.0, 0.0]), vel_in)
    v_out, w_out = physics.bounce_rh(vel_in, w_in, params)
    r = physics.BALL_RADIUS_CM
    vc_out_y = v_out[1] + r * w_out[0]
    assert abs(vc_out_y) < 1e-9

    # Corkscrew roll (+w_roll) kicks sideways on bounce; pure vertical yaw (+w_yaw) does not
    v_flat, _ = physics.bounce_rh(vel_in, np.zeros(3), params)
    v_roll, _ = physics.bounce_rh(
        vel_in, physics.spin_to_rh(np.array([0.0, 200.0, 0.0]), vel_in), params
    )
    v_yaw, _ = physics.bounce_rh(
        vel_in, physics.spin_to_rh(np.array([0.0, 0.0, 200.0]), vel_in), params
    )
    assert abs(v_roll[0]) > 20.0
    assert np.allclose(v_yaw[:2], v_flat[:2], atol=1e-9)


def test_bounce_and_rk4_support_batched_inputs():
    params = physics.PhysicsParams()
    pos = np.array([[50.0, -200.0, 20.0], [80.0, -50.0, 25.0]])
    vel = np.array([[10.0, 500.0, -200.0], [-20.0, -450.0, -180.0]])
    omega = np.array([[-200.0, 50.0, 30.0], [150.0, -40.0, -20.0]])

    p_b, v_b, w_b = physics.rk4_step(pos, vel, omega, 0.01, params)
    for i in range(2):
        p_i, v_i, w_i = physics.rk4_step(pos[i], vel[i], omega[i], 0.01, params)
        assert np.allclose(p_b[i], p_i)
        assert np.allclose(v_b[i], v_i)
        assert np.allclose(w_b[i], w_i)

    vb_out, wb_out = physics.bounce_rh(vel, omega, params)
    for i in range(2):
        vi_out, wi_out = physics.bounce_rh(vel[i], omega[i], params)
        assert np.allclose(vb_out[i], vi_out)
        assert np.allclose(wb_out[i], wi_out)


def test_crlb_post_bounce_strictly_improves_topspin_and_roll_identifiability():
    from experiments.spin_dl.identifiability import crlb_for_stroke
    from tt_data.pipeline import space

    # Synthetic angled tripod camera overlooking the table
    corners = np.array(
        [[0.32, 0.42], [0.62, 0.40], [0.80, 0.68], [0.22, 0.72]], dtype=float
    )
    camera = space.locate(corners, [], 1920, 1080)
    sample = dict(
        camera=camera,
        scale=1.0,
        pos0=np.array([70.0, 260.0, 22.0]),
        vel0=np.array([15.0, -480.0, 130.0]),
        t_bounce=0.42,
        t_pre=np.linspace(0.03, 0.39, 9),
        t_post=np.linspace(0.45, 0.66, 6),
    )
    pre_only = crlb_for_stroke(sample, (40.0, 0.0, 0.0), use_post=False, free_table_params=False)
    pre_post = crlb_for_stroke(sample, (40.0, 0.0, 0.0), use_post=True, free_table_params=True)
    assert pre_only is not None and pre_post is not None
    assert pre_post[0] < pre_only[0] * 0.7
    assert pre_post[1] < pre_only[1] * 0.5
