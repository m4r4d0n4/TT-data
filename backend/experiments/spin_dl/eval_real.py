"""Head-to-head benchmark: v1 (spin.py) vs. Physics v2 vs. Pure Neural vs. Hybrid.

Supports two modes:
  1. ``--mode sim``: evaluates all 3 new methods on held-out synthetic validation trajectories
     (MAE in rps, Top/Back F1, Sidespin F1, AURC risk-coverage, and ms/stroke).
  2. ``--mode real``: evaluates v1 + Physics v2 + Pure Neural + Hybrid on blind human ground
     truth from ``data/tools/spin_dl/labels_real.json`` (created with ``labeler.py``).

Run from ``backend/``:
    uv run python -m experiments.spin_dl.eval_real --mode sim --limit 300
    uv run python -m experiments.spin_dl.eval_real --mode real
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments.spin_dl.model import build_model
from experiments.spin_dl.sim import extract_real_strokes, load_dataset

RAD_PER_RPS = 2.0 * math.pi


def _hybrid_init(nn_out: dict[str, np.ndarray], i: int) -> np.ndarray:
    """Pack BiGRU/TCN bounce predictions into solver's 8-element vector (cm, cm/s, rad/s)."""
    return np.array(
        [
            float(nn_out["bounce_off"][i, 0]),
            float(nn_out["bounce_off"][i, 1]),
            float(nn_out["vel_in"][i, 0]),
            float(nn_out["vel_in"][i, 1]),
            float(nn_out["vel_in"][i, 2]),
            float(nn_out["spin_mean"][i, 0]) * RAD_PER_RPS,
            float(nn_out["spin_mean"][i, 1]) * RAD_PER_RPS,
            float(nn_out["spin_mean"][i, 2]) * RAD_PER_RPS,
        ],
        dtype=np.float64,
    )


def _load_neural(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = blob["arch"]
    model = build_model(arch).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, arch


def _risk_coverage(
    preds: list[str | None],
    confs: list[float],
    truths: list[str],
) -> dict:
    """Compute overall accuracy/coverage and accuracy at key coverage levels."""
    n = len(truths)
    if n == 0:
        return dict(n=0)
    accepted = [(p, t, c) for p, t, c in zip(preds, truths, confs, strict=True) if p is not None]
    cov = len(accepted) / n
    acc = sum(p == t for p, t, _ in accepted) / len(accepted) if accepted else 0.0

    # Risk-coverage curve over all items ranked by confidence (None gets conf=-1)
    order = np.argsort([-(c if p is not None else -1.0) for p, c in zip(preds, confs, strict=True)])
    corr = np.array([1.0 if preds[i] == truths[i] else 0.0 for i in order])
    cum_acc = np.cumsum(corr) / np.arange(1, n + 1)
    aurc = float(np.mean(1.0 - cum_acc))
    # Max coverage where precision >= 90%
    valid_90 = np.flatnonzero(cum_acc >= 0.90)
    cov_at_90 = float((valid_90[-1] + 1) / n) if len(valid_90) else 0.0
    return dict(
        n=n,
        coverage=round(cov, 3),
        precision=round(acc, 3),
        cov_at_90prec=round(cov_at_90, 3),
        aurc=round(aurc, 4),
    )


@torch.no_grad()
def _predict_neural_batch(
    model: torch.nn.Module, features: np.ndarray, device: torch.device
) -> dict[str, np.ndarray]:
    x = torch.from_numpy(features).to(device)
    out = model(x)
    top_p = torch.softmax(out["top_logits"], dim=-1).cpu().numpy()
    yaw_p = torch.softmax(out["yaw_logits"], dim=-1).cpu().numpy()
    return dict(
        spin_mean=out["spin_mean"].cpu().numpy(),
        spin_std=out["spin_std"].cpu().numpy(),
        vel_in=out["vel_in"].cpu().numpy(),
        bounce_off=out["bounce_off"].cpu().numpy(),
        top_probs=top_p,
        yaw_probs=yaw_p,
    )


def eval_sim(data_dir: Path, ckpt_path: Path, limit: int = 300) -> None:
    from experiments.spin_dl import solver

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_path = data_dir / "tools" / "spin_dl" / "sim_80k.npz"
    ds = load_dataset(ds_path)
    n = len(ds["lengths"])
    val_start = int(0.85 * n)
    sl = slice(val_start, min(n, val_start + limit))

    feats = ds["features"][sl]
    gt_spin = ds["spin_rps"][sl]
    is_serve = ds["is_serve"][sl]
    model, arch = _load_neural(ckpt_path, device)

    t0 = time.perf_counter()
    nn_out = _predict_neural_batch(model, feats, device)
    nn_ms = 1000.0 * (time.perf_counter() - t0) / len(feats)

    phys_spins, hyb_spins, nn_spins, gt_kept = [], [], [], []
    phys_times, hyb_times = [], []
    skipped = 0
    for i in range(len(feats)):
        n_tok = int(ds["lengths"][val_start + i])
        if n_tok < 5:
            skipped += 1
            continue
        f = feats[i, :n_tok]
        stroke = solver.CanonicalStroke(
            cam_pos=f[0, 3:6].astype(np.float64) * 500.0,
            rays=f[:, 0:3].astype(np.float64),
            dt=f[:, 6].astype(np.float64),
            is_post=f[:, 7] > 0.5,
            sigma_rad=1.5 / 1400.0,
            is_serve=bool(is_serve[i]),
        )
        try:
            tp0 = time.perf_counter()
            rp = solver.solve_physics(stroke)
            t_p = (time.perf_counter() - tp0) * 1000.0
            init_state = _hybrid_init(nn_out, i)
            th0 = time.perf_counter()
            rh = solver.solve_hybrid(stroke, init_state=init_state)
            t_h = (time.perf_counter() - th0) * 1000.0
        except ValueError:
            skipped += 1
            continue
        phys_times.append(t_p)
        hyb_times.append(t_h)
        phys_spins.append(rp.spin_rps)
        hyb_spins.append(rh.spin_rps)
        nn_spins.append(nn_out["spin_mean"][i])
        gt_kept.append(gt_spin[i])

    phys_arr = np.array(phys_spins)
    hyb_arr = np.array(hyb_spins)
    nn_arr = np.array(nn_spins)
    gt_arr = np.array(gt_kept)

    print(f"\n=== HELD-OUT SIM BENCHMARK (n={len(gt_arr)}, skipped={skipped}, arch={arch}) ===")
    strong = np.abs(gt_arr[:, 0]) > 15.0
    for name, pred, ms in [
        ("Physics v2 (cold)", phys_arr, float(np.mean(phys_times))),
        (f"Neural ({arch})", nn_arr, nn_ms),
        (f"Hybrid ({arch}+phys)", hyb_arr, nn_ms + float(np.mean(hyb_times))),
    ]:
        mae = np.mean(np.abs(pred - gt_arr), axis=0)
        med = np.median(np.abs(pred - gt_arr), axis=0)
        sign_acc = float(np.mean(np.sign(pred[strong, 0]) == np.sign(gt_arr[strong, 0])))
        print(
            f"  {name:20s} | MAE top/roll/yaw={mae[0]:5.1f}/{mae[1]:5.1f}/{mae[2]:5.1f} rps | "
            f"Med top={med[0]:4.1f} | sign(>15)={100 * sign_acc:5.1f}% | {ms:5.2f} ms/stroke"
        )


def intra_rater_agreement(labels: dict[str, dict]) -> tuple[int, float | None]:
    """Agreement between primary labels and blind ``is_retest`` duplicates on the same stroke."""
    primary = {
        v["stroke_key"]: v["top_back"]
        for v in labels.values()
        if not v.get("is_retest") and v.get("top_back") != "unclear"
    }
    pairs = [
        (primary[v["stroke_key"]], v["top_back"])
        for v in labels.values()
        if v.get("is_retest")
        and v.get("top_back") != "unclear"
        and v.get("stroke_key") in primary
    ]
    if not pairs:
        return 0, None
    return len(pairs), sum(a == b for a, b in pairs) / len(pairs)


def eval_real(data_dir: Path, ckpt_path: Path) -> None:
    from experiments.spin_dl import solver

    labels_path = data_dir / "tools" / "spin_dl" / "labels_real.json"
    if not labels_path.exists():
        print(f"No real labels found at {labels_path}. Run `labeler.py` first.")
        return
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    n_re, re_acc = intra_rater_agreement(labels)
    if n_re and re_acc is not None:
        print(f"Intra-rater blind retest consistency: {100 * re_acc:.1f}% (n={n_re})")

    samples = extract_real_strokes(data_dir, min_pre=2, min_post=2)
    by_key = {f"{s.match_id}:r{s.rally}:s{s.stroke_idx}": s for s in samples}

    gt_items = [
        (by_key[v["stroke_key"]], v)
        for v in labels.values()
        if not v.get("is_retest")
        and v.get("top_back") in ("top", "back")
        and v["stroke_key"] in by_key
    ]
    if not gt_items:
        print("No usable (top/back) labeled strokes matched yet.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, arch = _load_neural(ckpt_path, device)
    feats = np.stack([s.features for s, _ in gt_items], axis=0)
    nn_out = _predict_neural_batch(model, feats, device)

    truths = [v["top_back"] for _, v in gt_items]
    v1_preds = [s.v1_spin for s, _ in gt_items]
    v1_confs = [1.0 if p else 0.0 for p in v1_preds]

    nn_preds, nn_confs = [], []
    phys_preds, phys_confs = [], []
    hyb_preds, hyb_confs = [], []

    for i, (s, _) in enumerate(gt_items):
        p_back, _p_neu, p_top = nn_out["top_probs"][i]
        tb_conf = float(max(p_top, p_back))
        nn_preds.append(("top" if p_top >= p_back else "back") if tb_conf >= 0.55 else None)
        nn_confs.append(tb_conf)

        # Keep Hybrid and Physics v2 on one consistent z-score scale (abstain when <5 rays or fail)
        if len(s.dt) < 5:
            phys_preds.append(None)
            phys_confs.append(0.0)
            hyb_preds.append(None)
            hyb_confs.append(0.0)
            continue
        stroke = solver.CanonicalStroke(
            cam_pos=s.cam_pos_c,
            rays=s.rays_c,
            dt=s.dt,
            is_post=s.is_post,
            sigma_rad=s.sigma_rad,
            is_serve=s.is_serve,
        )
        try:
            rp = solver.solve_physics(stroke, free_table_params=True)
            z_p = abs(rp.spin_rps[0]) / max(rp.spin_std_rps[0], 1.0)
            phys_preds.append(("top" if rp.spin_rps[0] > 0 else "back") if z_p >= 1.5 else None)
            phys_confs.append(float(z_p))
        except ValueError:
            phys_preds.append(None)
            phys_confs.append(0.0)

        init_state = _hybrid_init(nn_out, i)
        try:
            rh = solver.solve_hybrid(stroke, init_state=init_state, free_table_params=True)
            z_h = abs(rh.spin_rps[0]) / max(rh.spin_std_rps[0], 1.0)
            hyb_preds.append(("top" if rh.spin_rps[0] > 0 else "back") if z_h >= 1.5 else None)
            hyb_confs.append(float(z_h))
        except ValueError:
            hyb_preds.append(None)
            hyb_confs.append(0.0)

    print(f"\n=== REAL BLIND GROUND TRUTH (n={len(gt_items)}, arch={arch}) ===")
    for name, preds, confs in [
        ("v1 (spin.py)", v1_preds, v1_confs),
        ("Physics v2", phys_preds, phys_confs),
        (f"Neural ({arch})", nn_preds, nn_confs),
        (f"Hybrid ({arch}+phys)", hyb_preds, hyb_confs),
    ]:
        m = _risk_coverage(preds, confs, truths)
        print(f"  {name:20s} | {m}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sim", "real"], default="sim")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parents[3] / "data"
    ckpt = Path(args.ckpt) if args.ckpt else data_dir / "tools" / "spin_dl" / "bigru_best.pt"
    if args.mode == "sim":
        eval_sim(data_dir, ckpt, limit=args.limit)
    else:
        eval_real(data_dir, ckpt)


if __name__ == "__main__":
    main()
