"""Strict Leave-One-Match-Out (LOMO) benchmark for Phase 2 multimodal spin fusion.

Evaluates 6 ablations with ZERO data leakage across the 5 real matches:
  1. Hybrid v2 (production baseline, trajectory-only)
  2. Pose kinematics only
  3. Optical flow only
  4. Visual ResNet18 (RGB + temporal frame-diff) only
  5. Contact cues only (Pose + Flow + Visual — NO trajectory!)
  6. Full Multimodal Fusion (Hybrid v2 + Pose + Flow + Visual)

Training folds combine human ground-truth labels from the 4 training matches with
high-confidence Hybrid v2 pseudo-labels (z >= 2.0, reproj <= 2.5 px) from unlabeled
strokes of those SAME 4 training matches. Held-out validation is STRICTLY on blind
human ground truth.

Run from ``backend/``:
    PYTHONPATH=. uv run python -m experiments.spin_dl.phase2.train_fusion
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.spin_dl.eval_real import _risk_coverage

CLS_MAP = {"back": 0, "neutral": 1, "top": 2}
INV_CLS = {0: "back", 1: "neutral", 2: "top"}


def _fit_svd(x_train: np.ndarray, k: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    xc = x_train - mean
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    comp = vt[: min(k, vt.shape[0])].T  # (D, k)
    proj = xc @ comp
    std = proj.std(axis=0, keepdims=True) + 1e-6
    return mean, comp, std


def _apply_svd(x: np.ndarray, mean: np.ndarray, comp: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) @ comp / std).astype(np.float32)


def _fit_std(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-6
    return mean, std


def _apply_std(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((x - mean) / std, -6.0, 6.0).astype(np.float32)


class _FusionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.35),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_ensemble(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    x_te: np.ndarray,
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55),
) -> np.ndarray:
    """Train a 5-seed regularized MLP ensemble (calibrated probabilities + OOD stability)."""
    # Class-balanced inverse-sqrt weights so minority 'top' is learned properly
    counts = np.bincount(y_tr, minlength=3).astype(np.float64)
    cls_w = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    cls_w = cls_w / cls_w.mean()

    tx = torch.from_numpy(x_tr)
    ty = torch.from_numpy(y_tr).long()
    tw = torch.from_numpy(w_tr * cls_w[y_tr]).float()
    te = torch.from_numpy(x_te)

    probs_sum = np.zeros((len(x_te), 3), dtype=np.float64)
    for seed in seeds:
        torch.manual_seed(seed)
        model = _FusionMLP(x_tr.shape[1], hidden=64)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        model.train()
        for _ in range(140):
            # Mild Gaussian feature noise regularization on small real dataset
            noisy = tx + 0.08 * torch.randn_like(tx)
            logits = model(noisy)
            per_item = F.cross_entropy(logits, ty, reduction="none")
            loss = (per_item * tw).sum() / tw.sum().clamp_min(1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            probs_sum += torch.softmax(model(te), dim=-1).numpy()
    return probs_sum / len(seeds)


def _macro_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    f1s = []
    for c in range(3):
        tp = int(np.sum((pred == c) & (truth == c)))
        fp = int(np.sum((pred == c) & (truth != c)))
        fn = int(np.sum((pred != c) & (truth == c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(f1s))


def run_lomo_benchmark(data_dir: Path, save_pose_model: bool = False) -> dict:
    feats_path = data_dir / "tools" / "spin_dl" / "phase2_feats.npz"
    labels_path = data_dir / "tools" / "spin_dl" / "labels_real.json"
    z = np.load(feats_path)
    keys = z["keys"]
    match_ids = z["match_ids"]
    is_serves = z["is_serves"]
    traj = z["traj"]
    pose = z["pose"]
    flow = z["flow"]
    vis_rgb = z["vis_rgb"]
    vis_diff = z["vis_diff"]

    raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))
    human_by_key = {
        v["stroke_key"]: CLS_MAP[v["top_back"]]
        for v in raw_labels.values()
        if not v.get("is_retest") and v.get("top_back") in CLS_MAP
    }
    human_y = np.array([human_by_key.get(str(k), -1) for k in keys], dtype=np.int64)

    # Extract Hybrid v2 baseline predictions from traj columns (w/30, z/3, err/4, ok)
    hyb_w = traj[:, 1] * 30.0
    hyb_z = traj[:, 3] * 3.0
    hyb_err = traj[:, 4] * 4.0
    hyb_ok = traj[:, 5] > 0.5
    hyb_abs_z = np.abs(hyb_z)

    # Pseudo-label mask on unlabeled strokes (never drawn from held-out match)
    pseudo_y = np.full(len(keys), -1, dtype=np.int64)
    pseudo_y[hyb_ok & (hyb_z >= 2.0) & (hyb_err <= 2.5)] = 2
    pseudo_y[hyb_ok & (hyb_z <= -2.0) & (hyb_err <= 2.5)] = 0

    unique_matches = sorted(set(str(m) for m in match_ids))
    modes = ["pose", "flow", "visual", "contact", "traj_pure", "fusion"]
    oof_probs = {m: np.zeros((len(keys), 3), dtype=np.float64) for m in modes}

    for held_match in unique_matches:
        is_te = match_ids == held_match
        is_tr_match = ~is_te

        tr_all = np.flatnonzero(is_tr_match)
        m_traj, s_traj = _fit_std(traj[tr_all, :12])  # exclude is_serve/is_near prior shortcuts
        m_pose, s_pose = _fit_std(pose[tr_all])
        m_flow, s_flow = _fit_std(flow[tr_all])
        m_rgb, c_rgb, s_rgb = _fit_svd(vis_rgb[tr_all], k=20)
        m_dif, c_dif, s_dif = _fit_svd(vis_diff[tr_all], k=20)

        f_traj = _apply_std(traj[:, :12], m_traj, s_traj)
        f_pose = _apply_std(pose, m_pose, s_pose)
        f_flow = _apply_std(flow, m_flow, s_flow)
        f_vis = np.hstack([
            _apply_svd(vis_rgb, m_rgb, c_rgb, s_rgb),
            _apply_svd(vis_diff, m_dif, c_dif, s_dif),
        ])

        # Leak-free training set: human labels (1.0) + unlabeled pseudo-labels (0.45)
        tr_human = np.flatnonzero(is_tr_match & (human_y >= 0))
        tr_pseudo = np.flatnonzero(is_tr_match & (human_y < 0) & (pseudo_y >= 0))
        tr_idx = np.concatenate([tr_human, tr_pseudo])
        y_tr = np.concatenate([human_y[tr_human], pseudo_y[tr_pseudo]])
        w_tr = np.concatenate([np.ones(len(tr_human)), np.full(len(tr_pseudo), 0.45)])
        te_idx = np.flatnonzero(is_te & (human_y >= 0))
        if not len(te_idx):
            continue

        feature_sets = dict(
            pose=f_pose,
            flow=f_flow,
            visual=f_vis,
            contact=np.hstack([f_pose, f_flow, f_vis]),
            traj_pure=f_traj,
            fusion=np.hstack([f_traj, f_pose, f_flow, f_vis]),
        )
        for name, feat_mat in feature_sets.items():
            oof_probs[name][te_idx] = _train_ensemble(
                feat_mat[tr_idx], y_tr, w_tr, feat_mat[te_idx]
            )

    eval_all = np.flatnonzero(human_y >= 0)
    eval_tb = np.flatnonzero((human_y == 0) | (human_y == 2))
    hyb_accepted_15 = hyb_ok & (hyb_abs_z >= 1.5) & (hyb_err <= 4.0)
    hyb_accepted_12 = hyb_ok & (hyb_abs_z >= 1.2) & (hyb_err <= 4.0)

    def _bal_acc(preds: list[str | None], truths: list[str]) -> tuple[float, float, float]:
        ok = [(p, t) for p, t in zip(preds, truths, strict=True) if p is not None]
        tops = [p == t for p, t in ok if t == "top"]
        backs = [p == t for p, t in ok if t == "back"]
        rt = float(np.mean(tops)) if tops else 0.0
        rb = float(np.mean(backs)) if backs else 0.0
        return rt, rb, 0.5 * (rt + rb)

    # Late-fusion cascade (note: thresholds tuned on LOMO; report Hybrid z>=1.2 separately too)
    def cascade_predict(idxs: np.ndarray) -> tuple[list[str | None], list[float]]:
        preds, confs = [], []
        for i in idxs:
            if hyb_accepted_12[i]:
                preds.append("top" if hyb_w[i] > 0 else "back")
                confs.append(float(hyb_abs_z[i]) + 1.0)
            else:
                pb, _pn, pt = oof_probs["pose"][i]
                rc = max(pb, pt) / max(pb + pt, 1e-6)
                if max(pb, pt) >= 0.55 and rc >= 0.85:
                    preds.append("top" if pt >= pb else "back")
                    confs.append(float(max(pb, pt)))
                else:
                    preds.append(None)
                    confs.append(0.0)
        return preds, confs

    def eval_split(title: str, idxs: np.ndarray) -> None:
        print(f"\n=== {title} (n={len(idxs)}) ===")
        if not len(idxs):
            return
        truths = [INV_CLS[int(human_y[i])] for i in idxs]
        h15_p = [("top" if hyb_w[i] > 0 else "back") if hyb_accepted_15[i] else None for i in idxs]
        h15_c = [float(hyb_abs_z[i]) if hyb_accepted_15[i] else 0.0 for i in idxs]
        h12_p = [("top" if hyb_w[i] > 0 else "back") if hyb_accepted_12[i] else None for i in idxs]
        h12_c = [float(hyb_abs_z[i]) if hyb_accepted_12[i] else 0.0 for i in idxs]
        c_preds, c_confs = cascade_predict(idxs)
        rows = [
            ("Hybrid v2 (z>=1.5)", h15_p, h15_c),
            ("Hybrid v2 (z>=1.2)", h12_p, h12_c),
            ("Cascade (Hyb->Pose)", c_preds, c_confs),
        ]
        for name in modes:
            p = oof_probs[name][idxs]
            p_b, p_t = p[:, 0], p[:, 2]
            rel_conf = np.maximum(p_b, p_t) / np.maximum(p_b + p_t, 1e-6)
            preds = [
                ("top" if p_t[k] >= p_b[k] else "back") if rel_conf[k] >= 0.65 else None
                for k in range(len(idxs))
            ]
            rows.append((name, preds, rel_conf.tolist()))

        for name, preds, confs in rows:
            m = _risk_coverage(preds, confs, truths)
            rt, rb, bal = _bal_acc(preds, truths)
            c90 = 100 * m["cov_at_90prec"]
            print(
                f"  {name:22s} | cov={100 * m['coverage']:5.1f}% | "
                f"prec={100 * m['precision']:5.1f}% | balAcc={100 * bal:5.1f}% "
                f"(t:{100 * rt:3.0f}/b:{100 * rb:3.0f}) | cov@90%={c90:5.1f}% | "
                f"AURC={m['aurc']:.4f}"
            )

    eval_split("LOMO TOP/BACK — ALL (rallies + serves)", eval_tb)
    eval_split(
        "LOMO TOP/BACK — RALLIES ONLY",
        np.array([i for i in eval_tb if not is_serves[i]], dtype=int),
    )
    eval_split(
        "LOMO TOP/BACK — SERVES ONLY",
        np.array([i for i in eval_tb if is_serves[i]], dtype=int),
    )

    print(f"\n=== STRICT PRECISION INCLUDING NEUTRALS AS ERRORS (n={len(eval_all)}) ===")
    all_truths = [INV_CLS[int(human_y[i])] for i in eval_all]
    for name, preds in [
        (
            "Hybrid v2 (z>=1.5)",
            [("top" if hyb_w[i] > 0 else "back") if hyb_accepted_15[i] else None for i in eval_all],
        ),
        (
            "Hybrid v2 (z>=1.2)",
            [("top" if hyb_w[i] > 0 else "back") if hyb_accepted_12[i] else None for i in eval_all],
        ),
        ("Cascade (Hyb->Pose)", cascade_predict(eval_all)[0]),
    ]:
        acc_items = [(p, t) for p, t in zip(preds, all_truths, strict=True) if p is not None]
        n_neu_fp = sum(t == "neutral" for _, t in acc_items)
        strict_prec = sum(p == t for p, t in acc_items) / max(1, len(acc_items))
        print(
            f"  {name:22s} | accepted={len(acc_items):3d}/{len(eval_all)} "
            f"| strictPrec(incl.neutral)={100 * strict_prec:5.1f}% | neutral_FP={n_neu_fp}"
        )

    print(f"\n=== LOMO 3-CLASS (back/neutral/top) — ALL (n={len(eval_all)}) ===")
    y_true3 = human_y[eval_all]
    for name in modes:
        pred3 = oof_probs[name][eval_all].argmax(axis=1)
        print(
            f"  {name:22s} | 3-class acc={100 * float(np.mean(pred3 == y_true3)):5.1f}% | "
            f"macro-F1={_macro_f1(pred3, y_true3):.3f}"
        )

    if save_pose_model:
        _train_and_save_pose_ensemble(
            data_dir / "tools" / "spin_dl" / "pose_spin.pt", pose, human_y, pseudo_y
        )
    return dict(n_eval=len(eval_all), n_tb=len(eval_tb))


def _train_and_save_pose_ensemble(
    out_path: Path, pose: np.ndarray, human_y: np.ndarray, pseudo_y: np.ndarray
) -> None:
    """Train final 5-seed PoseSpinMLP on all matches and export lightweight checkpoint."""
    mean, std = _fit_std(pose)
    x_all = _apply_std(pose, mean, std)
    tr_h = np.flatnonzero(human_y >= 0)
    tr_ps = np.flatnonzero((human_y < 0) & (pseudo_y >= 0))
    tr_idx = np.concatenate([tr_h, tr_ps])
    y_tr = np.concatenate([human_y[tr_h], pseudo_y[tr_ps]])
    w_tr = np.concatenate([np.ones(len(tr_h)), np.full(len(tr_ps), 0.45)])

    counts = np.bincount(y_tr, minlength=3).astype(np.float64)
    cls_w = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    cls_w = cls_w / cls_w.mean()
    tx = torch.from_numpy(x_all[tr_idx])
    ty = torch.from_numpy(y_tr).long()
    tw = torch.from_numpy(w_tr * cls_w[y_tr]).float()

    states = []
    for seed in (11, 22, 33, 44, 55):
        torch.manual_seed(seed)
        model = _FusionMLP(pose.shape[1], hidden=64)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)
        model.train()
        for _ in range(140):
            logits = model(tx + 0.08 * torch.randn_like(tx))
            loss = (F.cross_entropy(logits, ty, reduction="none") * tw).sum() / tw.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        states.append({k: v.cpu() for k, v in model.state_dict().items()})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            arch="pose_mlp_ens5",
            in_dim=int(pose.shape[1]),
            mean=torch.from_numpy(mean.astype(np.float32)),
            std=torch.from_numpy(std.astype(np.float32)),
            state_dicts=states,
        ),
        out_path,
    )
    npz_path = out_path.with_suffix(".npz")
    arrays: dict[str, np.ndarray] = dict(
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        n_members=np.array(len(states), dtype=np.int64),
    )
    for idx, sd in enumerate(states):
        for k, v in sd.items():
            arrays[f"m{idx}_{k}"] = v.numpy().astype(np.float32)
    np.savez_compressed(npz_path, **arrays)
    print(
        f"Saved final 5-seed pose ensemble -> {out_path} ({out_path.stat().st_size // 1024} KB) "
        f"and {npz_path} ({npz_path.stat().st_size // 1024} KB)"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--save-pose-model", action="store_true")
    args = parser.parse_args()
    run_lomo_benchmark(
        Path(__file__).resolve().parents[4] / "data", save_pose_model=args.save_pose_model
    )
