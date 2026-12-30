"""Cramér-Rao identifiability analysis for 3D spin at 30 fps monocular video.

Uses the REAL cameras and REAL stroke kinematics/sampling patterns from ``data/matches/``
to compute the theoretical lower bound (1-sigma standard error in rps) on estimating
``(w_top, w_roll, w_yaw)`` under:
  1. Pre-bounce only (current ``spin.py`` v1 regime)
  2. Pre + post-bounce with known table ``(mu, e)`` (e.g., per-match latent calibration)
  3. Pre + post-bounce with UNKNOWN per-shot ``(mu, e)`` (nuisance parameters marginalized)
  4. Serves (b1 -> b2 + post-b2)

Run from ``backend/``:
    PYTHONPATH=. uv run python -m experiments.spin_dl.identifiability
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments.spin_dl.physics import (
    BALL_RADIUS_CM,
    PhysicsParams,
    simulate_with_bounce_world,
)
from tt_data.pipeline import analysis, flight, report, spin, story, strokes

RAD_PER_RPS = 2.0 * math.pi


def _load_real_strokes(data_dir: Path) -> list[dict]:
    """Extract real stroke geometries, cameras, and actual WASB detection timestamps."""
    samples: list[dict] = []
    for folder in sorted((data_dir / "matches").iterdir()):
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
        size = np.array([1.0, width, height])
        ball = np.array(strokes.path_of(data.get("trail", ())), dtype=float).reshape(-1, 3) * size

        left = (meta.get("calibration") or {}).get("scoreboard_left_side", "near")
        points = analysis.read_points(folder / "analysis.json", left)
        results = report.outcomes(data, points, told)
        sides = data["sides"]

        rel = camera.position - np.array([76.25, 137.0, 0.0])
        azim = float(np.degrees(np.arctan2(abs(rel[0]), abs(rel[1]))))
        cam_type = "pro_behind" if azim < 10.0 else "amateur_angled"

        for idx, stories in enumerate(told["rallies"]):
            winner = results[idx][0]
            if winner == "none":
                continue
            tale, _ = story.pick(stories, report.end_of(winner, sides[idx]))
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
                    i_start, i_bounce = i, i + 1
                    is_serve = False
                elif (
                    ev == "serve"
                    and i + 2 < len(nodes)
                    and ev1 == "own"
                    and (nodes[i + 2].get("event") or nodes[i + 2].get("kind")) == "bounce"
                ):
                    i_start, i_bounce = i + 1, i + 2
                    is_serve = True
                else:
                    continue

                t0, tb = float(ts[i_start]), float(ts[i_bounce])
                t_next = float(ts[i_bounce + 1]) if i_bounce + 1 < len(nodes) else tb
                if tb - t0 < 0.08:
                    continue

                pre_mask = (ball[:, 0] > t0 + 0.015) & (ball[:, 0] < tb - 0.01)
                pre_s = ball[pre_mask]
                if len(pre_s):
                    exp = camera.project(flight.along(pts, ts, pushes, pre_s[:, 0]))
                    pre_s = pre_s[np.linalg.norm(exp - pre_s[:, 1:], axis=1) < spin.FAR * scale]

                post_s = np.empty((0, 3))
                if t_next - tb > 0.03:
                    post_mask = (ball[:, 0] > tb + 0.015) & (ball[:, 0] < t_next - 0.01)
                    post_s = ball[post_mask]
                    if len(post_s):
                        exp = camera.project(flight.along(pts, ts, pushes, post_s[:, 0]))
                        post_s = post_s[
                            np.linalg.norm(exp - post_s[:, 1:], axis=1) < spin.FAR * scale
                        ]

                a, b = flight.along(pts, ts, pushes, np.array([t0 + 0.005, t0 + 0.015]))
                vel0 = (b - a) / 0.01
                pos0 = pts[i_start].copy()
                samples.append(
                    dict(
                        match_id=folder.name,
                        cam_type=cam_type,
                        camera=camera,
                        scale=scale,
                        is_serve=is_serve,
                        pos0=pos0,
                        vel0=vel0,
                        t_bounce=tb - t0,
                        t_pre=pre_s[:, 0] - t0,
                        t_post=post_s[:, 0] - t0,
                    )
                )
    return samples


def crlb_for_stroke(
    sample: dict,
    spin_rps: tuple[float, float, float],
    *,
    use_post: bool,
    free_table_params: bool,
    sigma_px: float = 1.5,
) -> np.ndarray | None:
    """Compute 1-sigma CRLB (in rps) for ``(w_top, w_roll, w_yaw)`` on one stroke geometry.

    State vector theta:
      [pos0(3), vel0(3), w_top, w_roll, w_yaw, dt_bounce] (+ [mu, e] if free_table_params)
    Observations:
      - 2D projected pixels at ``t_pre`` (and ``t_post``), sigma = ``sigma_px * scale``
      - Table surface constraint ``bounce_z == BALL_RADIUS_CM`` (sigma = 0.5 cm)
      - Mild physical priors on ``(mu, e)`` if free (sigma_mu = 0.06, sigma_e = 0.04)
    """
    t_pre = sample["t_pre"]
    t_post = sample["t_post"] if use_post else np.empty(0)
    if len(t_pre) < 2 or (use_post and len(t_post) < 2):
        return None
    if not use_post and len(t_pre) < 4:
        return None

    camera = sample["camera"]
    px_std = sigma_px * sample["scale"]
    spin_rad = np.array(spin_rps, dtype=float) * RAD_PER_RPS
    base_params = PhysicsParams()

    theta0 = np.r_[sample["pos0"], sample["vel0"], spin_rad, sample["t_bounce"]]
    if free_table_params:
        theta0 = np.r_[theta0, base_params.friction, base_params.restitution]

    def forward(th: np.ndarray) -> np.ndarray:
        p = PhysicsParams(
            friction=float(th[10]) if free_table_params else base_params.friction,
            restitution=float(th[11]) if free_table_params else base_params.restitution,
        )
        pts_pre, b_pos, pts_post = simulate_with_bounce_world(
            th[0:3], th[3:6], th[6:9], t_pre, float(th[9]), t_post, params=p, dt=0.01
        )
        obs = []
        if len(pts_pre):
            obs.append((camera.project(pts_pre) / px_std).ravel())
        if len(pts_post):
            obs.append((camera.project(pts_post) / px_std).ravel())
        obs.append(np.array([(b_pos[2] - BALL_RADIUS_CM) / 0.5]))
        if free_table_params:
            obs.append(np.array([th[10] / 0.06, th[11] / 0.04]))
        return np.concatenate(obs)

    y0 = forward(theta0)
    base_steps = [0.2, 0.2, 0.2, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 0.001]
    steps = np.array(base_steps + ([0.005, 0.005] if free_table_params else []))
    jac = np.empty((len(y0), len(theta0)), dtype=float)
    for k in range(len(theta0)):
        th_p = theta0.copy()
        th_m = theta0.copy()
        th_p[k] += steps[k]
        th_m[k] -= steps[k]
        jac[:, k] = (forward(th_p) - forward(th_m)) / (2.0 * steps[k])

    fim = jac.T @ jac
    prior = np.zeros(len(theta0))
    prior[6:9] = 1.0 / (150.0 * RAD_PER_RPS) ** 2
    cov = np.linalg.pinv(fim + np.diag(prior))
    std_rad = np.sqrt(np.maximum(0.0, np.diag(cov)[6:9]))
    return std_rad / RAD_PER_RPS


def run_study(data_dir: Path) -> None:
    samples = _load_real_strokes(data_dir)
    regimes = [
        ("topspin (+40 rps, rolling)", (40.0, 0.0, 0.0)),
        ("backspin (-35 rps, sliding)", (-35.0, 0.0, 0.0)),
        ("pendulum (-20, +25 roll, +25 yaw)", (-20.0, 25.0, 25.0)),
    ]

    for group_name, pred in [
        (
            "RALLY - AMATEUR ANGLED (az 23-36°)",
            lambda s: not s["is_serve"] and s["cam_type"] == "amateur_angled",
        ),
        (
            "RALLY - PRO TELEPHOTO (az ~0°)",
            lambda s: not s["is_serve"] and s["cam_type"] == "pro_behind",
        ),
        ("SERVES - ALL CAMERAS (b1->b2 + post)", lambda s: s["is_serve"]),
    ]:
        subset = [s for s in samples if pred(s)]
        if len(subset) > 35:
            idx = np.linspace(0, len(subset) - 1, 35, dtype=int)
            subset = [subset[i] for i in idx]
        print(f"\n================ {group_name} (n={len(subset)}) ================")
        for reg_name, sp in regimes:
            print(f"  -- {reg_name} --")
            for mode_name, use_post, free_tbl in [
                ("Pre-bounce ONLY (v1)    ", False, False),
                ("Pre+Post (known mu, e)  ", True, False),
                ("Pre+Post (unknown mu, e)", True, True),
            ]:
                errs = []
                for s in subset:
                    res = crlb_for_stroke(s, sp, use_post=use_post, free_table_params=free_tbl)
                    if res is not None:
                        errs.append(res)
                if not errs:
                    print(f"    {mode_name}: no eligible samples")
                    continue
                arr = np.array(errs)
                med = np.median(arr, axis=0)
                ok_top = 100.0 * np.mean(arr[:, 0] < 12.0)
                ok_roll = 100.0 * np.mean(arr[:, 1] < 12.0)
                ok_yaw = 100.0 * np.mean(arr[:, 2] < 12.0)
                print(
                    f"    {mode_name} | n={len(arr):2d} | 1σ med rps: "
                    f"top={med[0]:5.1f} (<12:{ok_top:3.0f}%) | "
                    f"roll={med[1]:5.1f} (<12:{ok_roll:3.0f}%) | "
                    f"yaw={med[2]:5.1f} (<12:{ok_yaw:3.0f}%)"
                )


if __name__ == "__main__":
    run_study(Path(__file__).resolve().parents[3] / "data")
