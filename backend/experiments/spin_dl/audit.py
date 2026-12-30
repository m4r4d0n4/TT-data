"""Audit real match observability for 3D spin estimation (pre-bounce, post-bounce, serves).

Run from ``backend/``:
    uv run python -m experiments.spin_dl.audit
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tt_data.pipeline import analysis, flight, report, spin, story, strokes
from tt_data.pipeline.calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM


@dataclass
class StrokeObs:
    match_id: str
    rally: int
    is_serve: bool
    pre_seen: int
    post_seen: int
    own_seen: int  # serves only: detections between serve hit and own bounce
    pre_span: float
    post_span: float
    pre_check: str
    post_check: str | None
    has_v1_spin: bool
    median_err_px: float | None


def _clean_sights(ball, camera, points, times, pushes, start, end, scale):
    """WASB detections inside (start, end) close to the reconstructed 3D flight."""
    if end - start <= 0.025:
        return np.empty((0, 3)), np.empty(0)
    seen = ball[(ball[:, 0] > start + 0.015) & (ball[:, 0] < end - 0.01)]
    if not len(seen):
        return seen, np.empty(0)
    expected = camera.project(flight.along(points, times, pushes, seen[:, 0]))
    errs = np.linalg.norm(expected - seen[:, 1:], axis=1)
    keep = errs < spin.FAR * scale
    return seen[keep], errs[keep]


def audit_match(match_dir: Path) -> tuple[dict, list[StrokeObs]]:
    meta = json.loads((match_dir / "match.json").read_text(encoding="utf-8"))
    base = json.loads((match_dir / "analysis.json").read_text(encoding="utf-8"))
    extra = json.loads((match_dir / "strokes.json").read_text(encoding="utf-8"))
    told = json.loads((match_dir / "story.json").read_text(encoding="utf-8"))
    data = base | extra

    width = meta.get("width") or 1920
    height = meta.get("height") or 1080
    fps = meta.get("fps") or 30.0
    scale = width / 1920
    camera = story.camera_from(told["camera"])
    size = np.array([1.0, width, height])
    ball = np.array(strokes.path_of(data.get("trail", ())), dtype=float).reshape(-1, 3) * size

    # Camera geometry relative to table center
    center = np.array([TABLE_WIDTH_CM / 2, TABLE_LENGTH_CM / 2, 0.0])
    rel = camera.position - center
    horiz = float(np.hypot(rel[0], rel[1]))
    elev_deg = float(np.degrees(np.arctan2(rel[2], horiz)))
    azim_deg = float(np.degrees(np.arctan2(abs(rel[0]), abs(rel[1]))))

    left = (meta.get("calibration") or {}).get("scoreboard_left_side", "near")
    points = analysis.read_points(match_dir / "analysis.json", left)
    results = report.outcomes(data, points, told)

    # Load cached v1 spins if present
    v1_spins: dict[tuple[int, float], str | None] = {}
    spins_path = match_dir / "spins.json"
    if spins_path.exists():
        sp_data = json.loads(spins_path.read_text(encoding="utf-8"))
        for entry in (sp_data.get("rallies") or {}).values():
            for s in entry.get("strokes", ()):
                v1_spins[(s["rally"], round(s["time"], 2))] = s["spin"]

    sides = data["sides"]
    obs: list[StrokeObs] = []

    for idx, stories in enumerate(told["rallies"]):
        winner = results[idx][0]
        if winner == "none":
            continue
        tale, _ = story.pick(stories, report.end_of(winner, sides[idx]))
        if not tale or tale["checks"].count("wrong") > 0.45 * len(tale["checks"]):
            continue
        nodes = tale["nodes"]
        checks = tale["checks"]
        pts = np.array([n["at"] for n in nodes])
        ts = np.array([n["time"] for n in nodes])
        pushes = np.array(tale["pushes"])

        for i in range(len(nodes) - 1):
            ev = nodes[i].get("event") or nodes[i].get("kind")
            if ev not in ("serve", "hit"):
                continue
            is_serve = ev == "serve"
            if is_serve:
                # serve -> own bounce (i+1) -> opp bounce (i+2) -> next event (i+3)
                if i + 2 >= len(nodes):
                    continue
                e1 = nodes[i + 1].get("event") or nodes[i + 1].get("kind")
                e2 = nodes[i + 2].get("event") or nodes[i + 2].get("kind")
                if e1 != "own" or e2 != "bounce":
                    continue
                own_s, own_e = _clean_sights(ball, camera, pts, ts, pushes, ts[i], ts[i + 1], scale)
                pre_s, pre_e = _clean_sights(
                    ball, camera, pts, ts, pushes, ts[i + 1], ts[i + 2], scale
                )
                post_s, post_e = (
                    _clean_sights(ball, camera, pts, ts, pushes, ts[i + 2], ts[i + 3], scale)
                    if i + 3 < len(nodes)
                    else (np.empty((0, 3)), np.empty(0))
                )
                all_e = np.concatenate([own_e, pre_e, post_e])
                obs.append(
                    StrokeObs(
                        match_id=match_dir.name,
                        rally=idx,
                        is_serve=True,
                        own_seen=len(own_s),
                        pre_seen=len(pre_s),
                        post_seen=len(post_s),
                        pre_span=float(ts[i + 2] - ts[i + 1]),
                        post_span=float(ts[i + 3] - ts[i + 2]) if i + 3 < len(nodes) else 0.0,
                        pre_check=checks[i + 1],
                        post_check=checks[i + 2] if i + 2 < len(checks) else None,
                        has_v1_spin=False,
                        median_err_px=float(np.median(all_e) / scale) if len(all_e) else None,
                    )
                )
            else:
                e1 = nodes[i + 1].get("event") or nodes[i + 1].get("kind")
                if e1 != "bounce":
                    continue
                pre_s, pre_e = _clean_sights(ball, camera, pts, ts, pushes, ts[i], ts[i + 1], scale)
                post_s, post_e = (
                    _clean_sights(ball, camera, pts, ts, pushes, ts[i + 1], ts[i + 2], scale)
                    if i + 2 < len(nodes)
                    else (np.empty((0, 3)), np.empty(0))
                )
                all_e = np.concatenate([pre_e, post_e])
                t_key = round(float(ts[i]), 2)
                has_v1 = any(
                    v is not None
                    for (r, tk), v in v1_spins.items()
                    if r == idx and abs(tk - t_key) < 0.09
                )
                obs.append(
                    StrokeObs(
                        match_id=match_dir.name,
                        rally=idx,
                        is_serve=False,
                        own_seen=0,
                        pre_seen=len(pre_s),
                        post_seen=len(post_s),
                        pre_span=float(ts[i + 1] - ts[i]),
                        post_span=float(ts[i + 2] - ts[i + 1]) if i + 2 < len(nodes) else 0.0,
                        pre_check=checks[i],
                        post_check=checks[i + 1] if i + 1 < len(checks) else None,
                        has_v1_spin=has_v1,
                        median_err_px=float(np.median(all_e) / scale) if len(all_e) else None,
                    )
                )

    info = dict(
        id=match_dir.name,
        name=meta.get("name", match_dir.name)[:38],
        fps=round(fps, 1),
        res=f"{width}x{height}",
        cam_dist_m=round(float(np.linalg.norm(rel)) / 100, 2),
        elev_deg=round(elev_deg, 1),
        azim_deg=round(azim_deg, 1),
        focal_px=round(float(camera.focal), 0),
        cam_err_px=round(float(camera.error), 2),
    )
    return info, obs


def summarize(data_dir: Path) -> None:
    matches_dir = data_dir / "matches"
    all_obs: list[StrokeObs] = []
    print("=== MATCH CAMERAS ===")
    for folder in sorted(matches_dir.iterdir()):
        if not (folder / "story.json").exists():
            continue
        info, obs = audit_match(folder)
        all_obs.extend(obs)
        rallies = [o for o in obs if not o.is_serve]
        serves = [o for o in obs if o.is_serve]
        v1 = sum(o.has_v1_spin for o in rallies)
        pre4 = sum(o.pre_seen >= 4 for o in rallies)
        pre_post = sum(o.pre_seen >= 3 and o.post_seen >= 3 for o in rallies)
        tot6 = sum(o.pre_seen + o.post_seen >= 6 and o.post_seen >= 2 for o in rallies)
        srv_ok = sum(o.pre_seen >= 3 and o.post_seen >= 2 for o in serves)
        print(
            f"{info['id']} | {info['fps']:4.1f}fps {info['res']} "
            f"d={info['cam_dist_m']:.2f}m el={info['elev_deg']:4.1f}° az={info['azim_deg']:4.1f}° "
            f"f={info['focal_px']:.0f}px | rally={len(rallies):3d} (v1={v1:3d}, pre>=4={pre4:3d}, "
            f"pre>=3&post>=3={pre_post:3d}, pre+post>=6&post>=2={tot6:3d}) | "
            f"serves={len(serves):3d} (pre>=3&post>=2={srv_ok:3d}) | {info['name']}"
        )

    rallies = [o for o in all_obs if not o.is_serve]
    serves = [o for o in all_obs if o.is_serve]
    print(f"\n=== AGGREGATE RALLY STROKES (n={len(rallies)}) ===")
    for label, vals in [
        ("pre_seen (frames)", [o.pre_seen for o in rallies]),
        ("post_seen (frames)", [o.post_seen for o in rallies]),
        ("pre+post (frames)", [o.pre_seen + o.post_seen for o in rallies]),
        ("pre_span (ms)", [o.pre_span * 1000 for o in rallies]),
        ("post_span (ms)", [o.post_span * 1000 for o in rallies if o.post_span > 0]),
        ("median_err_px@1080p", [o.median_err_px for o in rallies if o.median_err_px is not None]),
    ]:
        arr = np.array(vals, dtype=float)
        p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
        print(
            f"  {label:22s}: p10={p10:5.1f}  p25={p25:5.1f}  p50={p50:5.1f}  "
            f"p75={p75:5.1f}  p90={p90:5.1f}"
        )

    n = len(rallies)
    v1_n = sum(o.has_v1_spin for o in rallies)
    pre4_n = sum(o.pre_seen >= 4 for o in rallies)
    pre_and_post = sum(o.pre_seen >= 2 and o.post_seen >= 2 for o in rallies)
    pre3_post3 = sum(o.pre_seen >= 3 and o.post_seen >= 3 for o in rallies)
    new_unlocked = sum(
        (not o.has_v1_spin) and o.pre_seen >= 2 and o.post_seen >= 2 for o in rallies
    )
    print(f"  v1 spin classified     : {v1_n}/{n} ({100 * v1_n / n:.1f}%)")
    print(f"  pre>=4 (v1 eligible)   : {pre4_n}/{n} ({100 * pre4_n / n:.1f}%)")
    print(f"  pre>=2 & post>=2       : {pre_and_post}/{n} ({100 * pre_and_post / n:.1f}%)")
    print(f"  pre>=3 & post>=3       : {pre3_post3}/{n} ({100 * pre3_post3 / n:.1f}%)")
    pct_new = 100 * new_unlocked / max(1, n - v1_n)
    print(f"  unclassified in v1 WITH pre>=2 & post>=2: {new_unlocked}/{n - v1_n} ({pct_new:.1f}%)")

    print(f"\n=== AGGREGATE SERVES (n={len(serves)}) ===")
    if serves:
        for label, vals in [
            ("own_seen (srv->b1)", [o.own_seen for o in serves]),
            ("pre_seen (b1->b2)", [o.pre_seen for o in serves]),
            ("post_seen (b2->next)", [o.post_seen for o in serves]),
            ("pre_span b1->b2 (ms)", [o.pre_span * 1000 for o in serves]),
            ("post_span b2->next(ms)", [o.post_span * 1000 for o in serves if o.post_span > 0]),
        ]:
            arr = np.array(vals, dtype=float)
            p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
            print(
                f"  {label:22s}: p10={p10:5.1f}  p25={p25:5.1f}  p50={p50:5.1f}  "
                f"p75={p75:5.1f}  p90={p90:5.1f}"
            )
        ns = len(serves)
        s32 = sum(o.pre_seen >= 3 and o.post_seen >= 2 for o in serves)
        s22 = sum(o.pre_seen >= 2 and o.post_seen >= 2 for o in serves)
        print(f"  b1->b2 >= 3 & post >= 2: {s32}/{ns} ({100 * s32 / ns:.1f}%)")
        print(f"  b1->b2 >= 2 & post >= 2: {s22}/{ns} ({100 * s22 / ns:.1f}%)")


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parents[3] / "data")
