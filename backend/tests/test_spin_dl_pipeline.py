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

        # Unknown / traversal match IDs must be rejected cleanly
        assert client.get("/api/video/unknown").status_code == 404
        assert client.get("/api/video/..%2Fetc%2Fpasswd").status_code == 404


def test_eval_real_edge_cases_and_intra_rater(tmp_path, monkeypatch, capsys):
    import json

    from experiments.spin_dl import eval_real

    # 1. Missing labels_real.json prints guidance without crashing
    ckpt = tmp_path / "bigru_best.pt"
    net = model.build_model("bigru")
    torch.save(dict(arch="bigru", state_dict=net.state_dict()), ckpt)
    eval_real.eval_real(tmp_path, ckpt)
    assert "No real labels found" in capsys.readouterr().out

    # 2. Intra-rater consistency on primary + blind retest duplicates
    n_re, acc = eval_real.intra_rater_agreement(
        dict(
            gt_0=dict(stroke_key="k1", top_back="top", is_retest=False),
            gt_1=dict(stroke_key="k2", top_back="back", is_retest=False),
            re_0=dict(stroke_key="k1", top_back="top", is_retest=True),
            re_1=dict(stroke_key="k2", top_back="top", is_retest=True),
        )
    )
    assert n_re == 2 and acc == 0.5

    # 3. eval_real handles < 5 rays cleanly without throwing ValueError
    labels_dir = tmp_path / "tools" / "spin_dl"
    labels_dir.mkdir(parents=True, exist_ok=True)
    (labels_dir / "labels_real.json").write_text(
        json.dumps(dict(gt_0=dict(stroke_key="m1:r0:s1", top_back="top", is_retest=False))),
        encoding="utf-8",
    )
    short_sample = sim.RealStrokeSample(
        match_id="m1",
        match_name="M1",
        rally=0,
        stroke_idx=1,
        is_serve=False,
        mine=True,
        t_hit=1.0,
        t_bounce=1.4,
        t_next=1.6,
        cam_pos_c=np.array([200.0, -500.0, 120.0]),
        rays_c=np.tile(np.array([[0.0, 1.0, 0.0]]), (4, 1)),
        dt=np.array([-0.2, -0.1, 0.1, 0.2]),
        is_post=np.array([False, False, True, True]),
        sigma_rad=1.5 / 1400.0,
        v1_spin="top",
        features=np.zeros((sim.MAX_SEQ_LEN, sim.FEATURE_DIM), dtype=np.float32),
        length=4,
        hit_world=np.zeros(3),
        bounce_world=np.zeros(3),
    )
    monkeypatch.setattr(eval_real, "extract_real_strokes", lambda *a, **kw: [short_sample])
    eval_real.eval_real(tmp_path, ckpt)
    out = capsys.readouterr().out
    assert "REAL BLIND GROUND TRUTH (n=1" in out
    assert "Hybrid" in out
