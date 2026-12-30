"""Extract and cache Phase 2 multimodal features (trajectory, 2D pose kinematics, visual crops).

For every rally hit and serve across ``data/matches/``, extracts:
  1. ``traj`` (14 dims): Hybrid v2 + BiGRU continuous spin/uncertainty/reprojection + geometry.
  2. ``pose`` (36 dims): Scale-normalized hitting-arm 2D kinematics around ``t_hit`` (pre-contact,
     contact sweep, follow-through velocities, wrist heights, elbow angle) from ``analysis.json``.
  3. ``flow`` (16 dims): Signed Farneback optical-flow orientation & vertical bias in the hitter
     crop around ``t_hit`` (captures upward loop vs. downward chop sweep even under motion blur).
  4. ``vis_rgb`` (512 dims) & ``vis_diff`` (512 dims): Frozen ResNet18 features on 5 hitter crops
     around ``t_hit`` and on temporal frame-difference motion maps ``I_{t+1} - I_{t-1}``.

Run from ``backend/``:
    PYTHONPATH=. uv run python -m experiments.spin_dl.phase2.features
"""

from __future__ import annotations

import json
import math
import time
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models as tv_models

from tt_data.pipeline import analysis, report, scenes, spin, spin_v2, story, strokes
from tt_data.pipeline.calibration import TABLE_LENGTH_CM

CROP_OFFSETS = (-0.10, -0.05, 0.0, 0.05, 0.10)  # seconds around t_hit
CROP_SIZE = 160
POSE_DIM = 36
FLOW_DIM = 16
TRAJ_DIM = 14


def _interp_joint(track: list[tuple[float, list]], t_query: float, j_idx: int) -> np.ndarray | None:
    pts = [(t, j[j_idx]) for t, j in track if j[j_idx] is not None]
    if not pts:
        return None
    ts = np.array([p[0] for p in pts], dtype=float)
    xy = np.array([p[1] for p in pts], dtype=float)
    if t_query < ts[0] - 0.15 or t_query > ts[-1] + 0.15:
        return None
    return np.array([np.interp(t_query, ts, xy[:, 0]), np.interp(t_query, ts, xy[:, 1])])


def extract_pose_kinematics(
    track: list[tuple[float, list]],
    t_hit: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, tuple[float, float, float] | None]:
    """Compute scale-normalized hitting-arm kinematics (36 dims) and hitter crop center/size.

    Returns ``(features (36,), crop_box=(cx_px, cy_px, box_px) | None)``.
    """
    feats = np.zeros(POSE_DIM, dtype=np.float32)
    if len(track) < 3:
        return feats, None

    scale_xy = np.array([width, height], dtype=float)

    def joint_px(t: float, idx: int) -> np.ndarray | None:
        p = _interp_joint(track, t, idx)
        return p * scale_xy if p is not None else None

    # Torso center & height at t_hit for scale normalization
    l_sh, r_sh = joint_px(t_hit, 5), joint_px(t_hit, 6)
    l_hip, r_hip = joint_px(t_hit, 11), joint_px(t_hit, 12)
    shoulders = [p for p in (l_sh, r_sh) if p is not None]
    hips = [p for p in (l_hip, r_hip) if p is not None]
    if not shoulders:
        return feats, None
    sh_mid = np.mean(shoulders, axis=0)
    if hips:
        hip_mid = np.mean(hips, axis=0)
        torso_len = float(np.linalg.norm(hip_mid - sh_mid))
        center = 0.65 * sh_mid + 0.35 * hip_mid
    elif len(shoulders) == 2:
        torso_len = float(1.3 * np.linalg.norm(l_sh - r_sh))
        center = sh_mid
    else:
        return feats, None
    torso_len = max(torso_len, 20.0)

    # Pick hitting arm: wrist with larger movement across [t_hit - 0.12, t_hit + 0.12]
    def arm_motion(w_idx: int) -> float:
        p0 = joint_px(t_hit - 0.12, w_idx)
        p1 = joint_px(t_hit, w_idx)
        p2 = joint_px(t_hit + 0.12, w_idx)
        if p0 is None or p1 is None or p2 is None:
            return -1.0
        return float(np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1))

    m_right, m_left = arm_motion(10), arm_motion(9)
    if m_right < 0 and m_left < 0:
        return feats, (float(center[0]), float(center[1]), float(torso_len * 3.2))
    is_right = m_right >= m_left
    w_idx, e_idx, s_idx = (10, 8, 6) if is_right else (9, 7, 5)
    off_w_idx, off_s_idx = (9, 5) if is_right else (10, 6)
    # Mirror x so hitting side is canonical regardless of left/right-handedness
    x_sign = 1.0 if is_right else -1.0

    def norm_pt(t: float, idx: int) -> np.ndarray:
        p = joint_px(t, idx)
        if p is None:
            return np.zeros(2, dtype=float)
        d = (p - center) / torso_len
        return np.array([d[0] * x_sign, d[1]], dtype=float)

    sample_ts = [-0.15, -0.09, -0.03, 0.03, 0.09, 0.15]
    wrists = np.array([norm_pt(t_hit + dt, w_idx) for dt in sample_ts])  # (6, 2)
    elbows = np.array([norm_pt(t_hit + dt, e_idx) for dt in sample_ts])  # (6, 2)
    off_w_hit = norm_pt(t_hit, off_w_idx)
    off_w_pre = norm_pt(t_hit - 0.15, off_w_idx)
    sh_hit = norm_pt(t_hit, s_idx)

    # Velocities (y > 0 is downward in image; y < 0 is upward topspin brush!)
    v_pre = (wrists[2] - wrists[0]) / 0.12
    v_contact = (wrists[3] - wrists[2]) / 0.06
    v_post = (wrists[5] - wrists[3]) / 0.12
    v_total = (wrists[5] - wrists[0]) / 0.30
    e_vel = (elbows[4] - elbows[1]) / 0.18

    # Elbow angles before, at, and after contact
    def elbow_angle(dt: float) -> float:
        s_p = norm_pt(t_hit + dt, s_idx)
        e_p = norm_pt(t_hit + dt, e_idx)
        w_p = norm_pt(t_hit + dt, w_idx)
        u, v = s_p - e_p, w_p - e_p
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-4 or nv < 1e-4:
            return 0.0
        return float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))

    ang_pre = elbow_angle(-0.10)
    ang_hit = elbow_angle(0.0)
    ang_post = elbow_angle(0.10)
    sh_rot = float(
        (norm_pt(t_hit + 0.10, s_idx)[0] - norm_pt(t_hit + 0.10, off_s_idx)[0])
        - (norm_pt(t_hit - 0.10, s_idx)[0] - norm_pt(t_hit - 0.10, off_s_idx)[0])
    )

    vec = np.concatenate([
        wrists.ravel(),  # 12
        v_pre,  # 2
        v_contact,  # 2
        v_post,  # 2
        v_total,  # 2
        e_vel,  # 2
        elbows[2],  # 2
        elbows[3],  # 2
        sh_hit,  # 2
        off_w_hit,  # 2
        off_w_hit - off_w_pre,  # 2
        np.array([ang_pre, ang_hit, ang_post, sh_rot]),  # 4
    ])  # total = 36
    feats[:] = np.clip(vec, -10.0, 10.0).astype(np.float32)

    # Crop centered around midpoint of torso and hitting wrist at contact
    w_hit_px = joint_px(t_hit, w_idx)
    crop_c = 0.6 * center + 0.4 * w_hit_px if w_hit_px is not None else center
    return feats, (float(crop_c[0]), float(crop_c[1]), float(torso_len * 3.4))


def _crop_frame(frame: np.ndarray, cx: float, cy: float, size_px: float) -> np.ndarray:
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    half = max(36, int(round(size_px * 0.5)))
    cx_i = int(np.clip(round(cx), 0, w - 1))
    cy_i = int(np.clip(round(cy), 0, h - 1))
    x0, y0 = cx_i - half, cy_i - half
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    crop = frame[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if crop.size == 0:
        return np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def compute_flow_features(crops: list[np.ndarray]) -> np.ndarray:
    """Two-window 6-bin optical-flow histograms + vertical/magnitude moments (16 dims)."""
    if len(crops) < 3:
        return np.zeros(FLOW_DIM, dtype=np.float32)
    grays = [cv2.cvtColor(cv2.resize(c, (80, 80)), cv2.COLOR_BGR2GRAY) for c in crops]
    # Pair 0->2 (pre->contact) and Pair 2->4 (contact->post)
    feats = []
    for a, b in ((0, 2), (2, 4)):
        flow = cv2.calcOpticalFlowFarneback(
            grays[a], grays[b], None, 0.5, 2, 11, 2, 5, 1.1, 0
        )
        fx, fy = flow[..., 0], flow[..., 1]
        mag = np.hypot(fx, fy)
        # Focus on top-25% moving pixels (the player's arm/racket, ignoring static background)
        thresh = max(0.5, float(np.percentile(mag, 75)))
        active = mag >= thresh
        if not np.any(active):
            feats.extend([0.0] * 8)
            continue
        ang = np.arctan2(fy[active], fx[active])  # [-pi, pi], -pi/2 is UP, +pi/2 is DOWN
        w = mag[active]
        hist, _ = np.histogram(ang, bins=6, range=(-math.pi, math.pi), weights=w)
        hist = hist / (hist.sum() + 1e-6)
        mean_vy = float(np.average(fy[active], weights=w)) / (float(np.mean(w)) + 1e-6)
        mean_mag = min(10.0, float(np.mean(w))) / 10.0
        feats.extend(hist.tolist() + [mean_vy, mean_mag])
    return np.array(feats, dtype=np.float32)


class _VisualEncoder:
    def __init__(self, device: torch.device):
        self.device = device
        base = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        base.fc = torch.nn.Identity()
        self.net = base.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, crops_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        # RGB stack: (5, 3, H, W)
        rgb = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr], axis=0)
        t_rgb = torch.from_numpy(rgb).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        t_rgb = (t_rgb - self.mean) / self.std
        f_rgb = self.net(t_rgb).mean(dim=0).cpu().numpy()

        # Signed temporal frame-difference motion maps centered at 0.5 (amplified 2.5x)
        diffs = []
        for a, b in ((0, 2), (1, 3), (2, 4)):
            delta = (rgb[b].astype(np.float32) - rgb[a].astype(np.float32)) / 255.0
            diffs.append(np.clip(0.5 + 2.5 * delta, 0.0, 1.0))
        t_diff = torch.from_numpy(np.stack(diffs, axis=0)).to(self.device).permute(0, 3, 1, 2)
        t_diff = (t_diff - self.mean) / self.std
        f_diff = self.net(t_diff).mean(dim=0).cpu().numpy()
        return f_rgb.astype(np.float32), f_diff.astype(np.float32)


def extract_all(data_dir: Path) -> Path:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = _VisualEncoder(device)
    weights_path = data_dir / "tools" / "spin_dl" / "bigru_best.pt"
    if not weights_path.is_file():
        weights_path = None

    keys: list[str] = []
    match_ids: list[str] = []
    is_serves: list[bool] = []
    traj_list: list[np.ndarray] = []
    pose_list: list[np.ndarray] = []
    flow_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    diff_list: list[np.ndarray] = []

    t0 = time.perf_counter()
    for folder in sorted((data_dir / "matches").iterdir()):
        if not (folder / "story.json").exists() or not (folder / "match.mp4").exists():
            continue
        meta = json.loads((folder / "match.json").read_text(encoding="utf-8"))
        base = json.loads((folder / "analysis.json").read_text(encoding="utf-8"))
        extra = json.loads((folder / "strokes.json").read_text(encoding="utf-8"))
        told = json.loads((folder / "story.json").read_text(encoding="utf-8"))
        data = base | extra

        width = meta.get("width") or 1920
        height = meta.get("height") or 1080
        scale = width / 1920
        size_xy = np.array([width, height], dtype=float)
        camera = story.camera_from(told["camera"])
        cam_pos_rh = spin_v2.world_to_rh(camera.position)
        sigma_rad = float(1.5 * scale / camera.focal)
        raw_ball = strokes.path_of(data.get("trail", ()))
        ball = np.array(raw_ball, dtype=float).reshape(-1, 3) * np.array([1.0, width, height])

        left = (meta.get("calibration") or {}).get("scoreboard_left_side", "near")
        points = analysis.read_points(folder / "analysis.json", left)
        results = report.outcomes(data, points, told)
        sides = data["sides"]
        pose_times = [p["time"] for p in data["poses"]]

        cap = cv2.VideoCapture(str(folder / "match.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Collect match strokes first so BiGRU runs in one fast batch per match
        pending = []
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
                    i_hit, i_start, i_bounce, is_serve = i, i, i + 1, False
                elif (
                    ev == "serve"
                    and i + 2 < len(nodes)
                    and ev1 == "own"
                    and (nodes[i + 2].get("event") or nodes[i + 2].get("kind")) == "bounce"
                ):
                    i_hit, i_start, i_bounce, is_serve = i, i + 1, i + 2, True
                else:
                    continue

                t_hit, t0_s, tb = float(ts[i_hit]), float(ts[i_start]), float(ts[i_bounce])
                t_next = float(ts[i_bounce + 1]) if i_bounce + 1 < len(nodes) else tb
                pre_s = spin._clean_segment(ball, camera, pts, ts, pushes, t0_s, tb, scale)
                post_s = spin._clean_segment(ball, camera, pts, ts, pushes, tb, t_next, scale)

                canon = None
                if (
                    tb - t0_s >= 0.08
                    and t_next - tb >= 0.03
                    and len(pre_s) >= 2
                    and len(post_s) >= 2
                    and len(pre_s) + len(post_s) >= 5
                ):
                    start_rh = spin_v2.world_to_rh(pts[i_start])
                    bounce_rh = spin_v2.world_to_rh(pts[i_bounce])
                    flight_xy = bounce_rh[:2] - start_rh[:2]
                    if np.linalg.norm(flight_xy) >= 10.0:
                        both = np.vstack([pre_s, post_s])
                        is_post = np.r_[np.zeros(len(pre_s), bool), np.ones(len(post_s), bool)]
                        flat = (camera.straighten(both[:, 1:]) - camera.centre) / camera.focal
                        cam_rays = np.c_[flat, np.ones(len(flat))] @ camera.rotation
                        cam_rays /= np.linalg.norm(cam_rays, axis=1, keepdims=True)
                        cam_c, rays_c = spin_v2.canonicalize_rays(
                            cam_pos_rh, spin_v2.world_to_rh(cam_rays), bounce_rh[:2], flight_xy
                        )
                        canon = spin_v2.CanonicalStroke(
                            cam_c, rays_c, both[:, 0] - tb, is_post, sigma_rad, is_serve
                        )

                # Speed & bounce depth geometry (available even when spin_v2 abstains)
                span_pre = max(tb - t0_s, 0.05)
                speed_cm = float(np.linalg.norm(pts[i_bounce] - pts[i_start]) / span_pre)
                hitter_side = nodes[i_hit]["side"]
                # Depth on receiver's side (0 at net, 1 at end line)
                b_y = float(pts[i_bounce][1])
                depth_r = (
                    (TABLE_LENGTH_CM / 2 - b_y) / (TABLE_LENGTH_CM / 2)
                    if hitter_side == "near"
                    else (b_y - TABLE_LENGTH_CM / 2) / (TABLE_LENGTH_CM / 2)
                )

                pending.append(
                    dict(
                        key=f"{folder.name}:r{r_idx}:s{i_hit}",
                        t_hit=t_hit,
                        hitter_side=hitter_side,
                        hit_world=pts[i_hit],
                        is_serve=is_serve,
                        pre_n=len(pre_s),
                        post_n=len(post_s),
                        span_pre=tb - t0_s,
                        span_post=max(0.0, t_next - tb),
                        speed_cm=speed_cm,
                        depth_r=float(np.clip(depth_r, 0.0, 1.5)),
                        canon=canon,
                    )
                )

        # Batch BiGRU init + Hybrid solve for all eligible strokes in this match
        canon_items = [p["canon"] for p in pending if p["canon"] is not None]
        inits = spin_v2._predict_inits(canon_items, weights_path)
        init_iter = iter(inits)

        for item in pending:
            nn_w, hyb_w, hyb_std, hyb_z, hyb_err, hyb_ok = 0.0, 0.0, 30.0, 0.0, 10.0, 0.0
            if item["canon"] is not None:
                init = next(init_iter)
                if init is not None:
                    nn_w = float(init[5] / spin_v2.RAD_PER_RPS)
                try:
                    res = spin_v2.solve(item["canon"], init_state=init, free_table_params=True)
                    hyb_w = float(res.spin_rps[0])
                    hyb_std = float(res.spin_std_rps[0])
                    hyb_z = float(hyb_w / max(hyb_std, 1.0))
                    hyb_err = float(res.reproj_err_px)
                    hyb_ok = 1.0
                except ValueError:
                    pass

            traj_vec = np.array(
                [
                    nn_w / 30.0,
                    hyb_w / 30.0,
                    min(hyb_std, 50.0) / 20.0,
                    np.clip(hyb_z, -10.0, 10.0) / 3.0,
                    min(hyb_err, 10.0) / 4.0,
                    hyb_ok,
                    min(item["pre_n"], 20) / 10.0,
                    min(item["post_n"], 15) / 10.0,
                    item["span_pre"],
                    item["span_post"],
                    item["speed_cm"] / 500.0,
                    item["depth_r"],
                    1.0 if item["is_serve"] else 0.0,
                    1.0 if item["hitter_side"] == "near" else 0.0,
                ],
                dtype=np.float32,
            )

            # Pose kinematics around t_hit using scenes.follow for clean hitter tracking
            t_hit = item["t_hit"]
            lo = bisect_left(pose_times, t_hit - 0.5)
            hi = bisect_left(pose_times, t_hit + 0.5)
            track = scenes.follow(data["poses"][lo:hi], camera, size_xy, item["hitter_side"])
            pose_vec, box = extract_pose_kinematics(track, t_hit, width, height)

            # Fallback crop center from 3D hit projection if pose missing
            if box is None:
                px = camera.project(item["hit_world"])[0]
                box = (float(px[0]), float(px[1]), float(height * 0.30))

            # Extract 5 video crops around t_hit
            crops = []
            for dt_off in CROP_OFFSETS:
                f_idx = int(np.clip(round((t_hit + dt_off) * fps), 0, max(0, total_frames - 1)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    crops.append(_crop_frame(frame, *box))
            if len(crops) == len(CROP_OFFSETS):
                flow_vec = compute_flow_features(crops)
                f_rgb, f_diff = encoder.encode(crops)
            else:
                flow_vec = np.zeros(FLOW_DIM, dtype=np.float32)
                f_rgb = np.zeros(512, dtype=np.float32)
                f_diff = np.zeros(512, dtype=np.float32)

            keys.append(item["key"])
            match_ids.append(folder.name)
            is_serves.append(item["is_serve"])
            traj_list.append(traj_vec)
            pose_list.append(pose_vec)
            flow_list.append(flow_vec)
            rgb_list.append(f_rgb)
            diff_list.append(f_diff)

        cap.release()
        dt_s = time.perf_counter() - t0
        print(f"Extracted {len(pending):3d} strokes from {folder.name} ({dt_s:.1f}s)")

    out_path = data_dir / "tools" / "spin_dl" / "phase2_feats.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        keys=np.array(keys),
        match_ids=np.array(match_ids),
        is_serves=np.array(is_serves, dtype=np.bool_),
        traj=np.stack(traj_list, axis=0),
        pose=np.stack(pose_list, axis=0),
        flow=np.stack(flow_list, axis=0),
        vis_rgb=np.stack(rgb_list, axis=0),
        vis_diff=np.stack(diff_list, axis=0),
    )
    print(f"Saved {len(keys)} multimodal strokes -> {out_path} in {time.perf_counter() - t0:.1f}s")
    return out_path


if __name__ == "__main__":
    extract_all(Path(__file__).resolve().parents[4] / "data")
