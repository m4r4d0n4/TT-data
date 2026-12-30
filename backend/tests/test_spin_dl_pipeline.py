"""Unit tests for synthetic generator, canonicalization, neural models, and blind labeler."""

from __future__ import annotations

import numpy as np
import torch
from fastapi.testclient import TestClient

from experiments.spin_dl import labeler, model, sim


def test_backward_rk4_matches_forward_physics():
    assert sim._check_physics_consistency() < 0.05


def test_canonicalize_rays_is_rotation_invariant():
    cam = np.array([300.0, -400.0, 150.0])
    rays = np.array([[0.1, 0.9, -0.2], [-0.1, 0.85, -0.15]])
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    bounce = np.array([75.0, -100.0])
    fdir = np.array([15.0, 120.0])

    c1, r1, _ = sim.canonicalize_rays(cam, rays, bounce, fdir)
    # Rotate entire world by 57 degrees around Z: canonical representation must be identical
    ang = np.radians(57.0)
    rot = sim._rot_z(ang)
    cam2 = cam @ rot.T
    rays2 = rays @ rot.T
    bounce2 = (np.array([bounce[0], bounce[1], 0.0]) @ rot.T)[:2]
    fdir2 = (np.array([fdir[0], fdir[1], 0.0]) @ rot.T)[:2]
    c2, r2, _ = sim.canonicalize_rays(cam2, rays2, bounce2, fdir2)

    assert np.allclose(c1, c2, atol=1e-6)
    assert np.allclose(r1, r2, atol=1e-6)


def test_generate_synthetic_dataset_and_train_step():
    ds = sim.generate_synthetic_dataset(48, seed=7, batch_size=32)
    assert ds["features"].shape == (48, sim.MAX_SEQ_LEN, sim.FEATURE_DIM)
    assert np.all(ds["lengths"] >= 4)
    assert np.isfinite(ds["features"]).all()
    assert np.isfinite(ds["spin_rps"]).all()

    x = torch.from_numpy(ds["features"][:16])
    sp = torch.from_numpy(ds["spin_rps"][:16])
    vel = torch.from_numpy(ds["vel_in"][:16])
    boff = torch.from_numpy(ds["bounce_off"][:16])

    for arch in ("bigru", "tcn"):
        net = model.build_model(arch)
        out = net(x)
        assert out["spin_mean"].shape == (16, 3)
        assert out["spin_std"].shape == (16, 3) and (out["spin_std"] > 0).all()
        assert out["top_logits"].shape == (16, 3)
        loss, parts = model.compute_loss(out, sp, vel, boff)
        assert torch.isfinite(loss) and parts["total"] > 0
        loss.backward()


def test_blind_labeler_saves_labels_without_leaking_predictions(tmp_path):
    queue = [
        dict(
            item_id="gt_0000",
            stroke_key="m1:r0:s1",
            match_id="m1",
            match_name="Match 1",
            rally=0,
            stroke_idx=1,
            is_serve=False,
            mine=True,
            t_hit=1.2,
            t_bounce=1.6,
            t_next=1.9,
            clip_start=0.85,
            clip_end=2.25,
            is_retest=False,
        )
    ]
    app = labeler.create_labeler_app(tmp_path, queue_items=queue)
    with TestClient(app) as client:
        res = client.get("/api/queue")
        assert res.status_code == 200
        body = res.json()
        assert len(body["items"]) == 1
        assert "v1_spin" not in body["items"][0]

        saved = client.post(
            "/api/labels",
            json=dict(item_id="gt_0000", top_back="top", side="left"),
        )
        assert saved.status_code == 200 and saved.json()["saved"] == 1

        after = client.get("/api/queue").json()
        assert after["labels"]["gt_0000"]["top_back"] == "top"
        assert after["labels"]["gt_0000"]["side"] == "left"
