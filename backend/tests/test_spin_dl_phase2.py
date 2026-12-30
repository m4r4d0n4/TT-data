"""Unit tests for Phase 2 pose kinematics, optical flow motion features, and fusion MLP."""

from __future__ import annotations

import numpy as np

from experiments.spin_dl.phase2 import features, train_fusion


def _make_pose_track(dy_per_sec: float, is_right: bool = True) -> list[tuple[float, list]]:
    """Synthetic 17-keypoint COCO pose track moving the hitting wrist + rotating shoulders."""
    track = []
    for t in np.linspace(0.7, 1.3, 19):
        kp = [None] * 17
        dt = t - 1.0
        sh_shift = 0.04 * dt
        kp[5] = [0.46 - sh_shift, 0.40]  # left shoulder
        kp[6] = [0.54 + sh_shift, 0.40]  # right shoulder
        kp[11] = [0.47, 0.60]  # left hip
        kp[12] = [0.53, 0.60]  # right hip
        wy = 0.50 + dy_per_sec * dt
        kp[7], kp[9] = [0.42, 0.50], [0.43, 0.52]
        kp[8], kp[10] = [0.58, 0.50], [0.62, wy]
        if not is_right:
            # Exact horizontal mirror across x=0.5 swapping left/right COCO joint pairs
            mirrored = [None] * 17
            for a, b in ((5, 6), (7, 8), (9, 10), (11, 12)):
                mirrored[a] = [1.0 - kp[b][0], kp[b][1]]
                mirrored[b] = [1.0 - kp[a][0], kp[a][1]]
            kp = mirrored
        track.append((float(t), kp))
    return track


def test_pose_kinematics_distinguishes_upward_vs_downward_and_is_hand_invariant():
    f_up_r, box_r = features.extract_pose_kinematics(_make_pose_track(-0.30, True), 1.0, 1920, 1080)
    f_dn_r, _ = features.extract_pose_kinematics(_make_pose_track(+0.30, True), 1.0, 1920, 1080)
    f_up_l, _ = features.extract_pose_kinematics(_make_pose_track(-0.30, False), 1.0, 1920, 1080)

    assert box_r is not None
    # Index 15 is v_contact_y: upward topspin brush (< 0) vs downward backspin slice (> 0)
    assert f_up_r[15] < -0.5 and f_dn_r[15] > 0.5
    # Non-zero shoulder rotation must also match identically across mirrored left/right players
    assert abs(f_up_r[35]) > 0.05
    assert np.allclose(f_up_r, f_up_l, atol=1e-4)


def test_crop_frame_handles_out_of_bounds_centers_safely():
    frame = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    for cx, cy in ((2100.0, 500.0), (-200.0, -150.0), (0.0, 1079.0)):
        crop = features._crop_frame(frame, cx, cy, 180.0)
        assert crop.shape == (features.CROP_SIZE, features.CROP_SIZE, 3)


def test_optical_flow_captures_vertical_swing_direction():
    def make_crops(dy: int) -> list[np.ndarray]:
        crops = []
        for k in range(5):
            img = np.zeros((160, 160, 3), dtype=np.uint8)
            y = 80 + (k - 2) * dy
            img[y - 12 : y + 12, 68:92] = 240
            crops.append(img)
        return crops

    flow_up = features.compute_flow_features(make_crops(-8))
    flow_dn = features.compute_flow_features(make_crops(+8))
    # Indices 6 and 14 are mean_vy for pre->contact and contact->post
    assert flow_up[6] < -0.3 and flow_dn[6] > 0.3
    assert flow_up[14] < -0.3 and flow_dn[14] > 0.3


def test_svd_and_fusion_ensemble_output_valid_probabilities():
    rng = np.random.default_rng(0)
    x_tr = rng.normal(0.0, 1.0, size=(30, 12)).astype(np.float32)
    y_tr = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=np.int64)
    x_tr[y_tr == 0, 0] -= 2.5
    x_tr[y_tr == 2, 0] += 2.5
    w_tr = np.ones(30, dtype=np.float64)

    mean, comp, std = train_fusion._fit_svd(x_tr, k=6)
    z_tr = train_fusion._apply_svd(x_tr, mean, comp, std)
    probs = train_fusion._train_ensemble(z_tr, y_tr, w_tr, z_tr[:6], seeds=(1, 2))
    assert probs.shape == (6, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(probs >= 0.0)
