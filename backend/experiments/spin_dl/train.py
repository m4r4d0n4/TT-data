"""Train and compare BiGRU vs. TCN spin estimators on synthetic 3D trajectories (RTX 3060).

Run from ``backend/``:
    uv run python -m experiments.spin_dl.train --arch both --samples 80000 --epochs 28
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.spin_dl.model import (
    CLASS_THRESH_RPS,
    build_model,
    compute_loss,
    spin_to_class,
)
from experiments.spin_dl.sim import generate_synthetic_dataset, load_dataset, save_dataset


def _macro_f1(pred: np.ndarray, target: np.ndarray, num_classes: int = 3) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(np.sum((pred == c) & (target == c)))
        fp = int(np.sum((pred == c) & (target != c)))
        fn = int(np.sum((pred != c) & (target == c)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(f1s))


def _selective_accuracy(
    probs: np.ndarray,
    target: np.ndarray,
    coverage_target: float = 0.70,
) -> tuple[float, float]:
    """Precision at ``coverage_target`` (sorting by top-1 confidence) and AURC."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == target).astype(np.float64)
    order = np.argsort(-conf)
    sorted_corr = correct[order]
    n = len(sorted_corr)
    k = max(1, int(round(coverage_target * n)))
    acc_at_cov = float(sorted_corr[:k].mean())
    cum_err = 1.0 - np.cumsum(sorted_corr) / np.arange(1, n + 1)
    aurc = float(cum_err.mean())
    return acc_at_cov, aurc


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_mu, all_std, all_tgt = [], [], []
    all_top_p, all_yaw_p = [], []
    all_vel_err = []
    for feats, spin_rps, vel_in, _bounce in loader:
        feats = feats.to(device, non_blocking=True)
        out = model(feats)
        all_mu.append(out["spin_mean"].cpu().numpy())
        all_std.append(out["spin_std"].cpu().numpy())
        all_tgt.append(spin_rps.numpy())
        all_top_p.append(torch.softmax(out["top_logits"], dim=-1).cpu().numpy())
        all_yaw_p.append(torch.softmax(out["yaw_logits"], dim=-1).cpu().numpy())
        all_vel_err.append(
            np.linalg.norm(out["vel_in"].cpu().numpy() - vel_in.numpy(), axis=1)
        )

    mu = np.concatenate(all_mu, axis=0)
    std = np.concatenate(all_std, axis=0)
    tgt = np.concatenate(all_tgt, axis=0)
    top_p = np.concatenate(all_top_p, axis=0)
    yaw_p = np.concatenate(all_yaw_p, axis=0)
    mae = np.mean(np.abs(mu - tgt), axis=0)
    # Calibration check: fraction of targets within +-1 predicted sigma (ideal ~68.3%)
    cal_1s = np.mean(np.abs(mu - tgt) <= std, axis=0)

    top_tgt = spin_to_class(torch.from_numpy(tgt[:, 0])).numpy()
    yaw_tgt = spin_to_class(torch.from_numpy(tgt[:, 2])).numpy()
    top_f1 = _macro_f1(top_p.argmax(axis=1), top_tgt)
    yaw_f1 = _macro_f1(yaw_p.argmax(axis=1), yaw_tgt)
    top_acc70, top_aurc = _selective_accuracy(top_p, top_tgt, 0.70)
    yaw_acc70, yaw_aurc = _selective_accuracy(yaw_p, yaw_tgt, 0.70)
    # Strict sign accuracy on non-neutral strokes (|w_top| > 15 rps)
    strong = np.abs(tgt[:, 0]) > 15.0
    sign_acc = float(np.mean(np.sign(mu[strong, 0]) == np.sign(tgt[strong, 0])))

    return dict(
        mae_top_rps=round(float(mae[0]), 2),
        mae_roll_rps=round(float(mae[1]), 2),
        mae_yaw_rps=round(float(mae[2]), 2),
        cal_1sigma=[round(float(c), 3) for c in cal_1s],
        top_f1=round(top_f1, 4),
        top_acc_at_70cov=round(top_acc70, 4),
        top_aurc=round(top_aurc, 4),
        top_sign_acc_gt15=round(sign_acc, 4),
        yaw_f1=round(yaw_f1, 4),
        yaw_acc_at_70cov=round(yaw_acc70, 4),
        yaw_aurc=round(yaw_aurc, 4),
        vel_err_cm_s=round(float(np.median(np.concatenate(all_vel_err))), 1),
        class_thresh_rps=CLASS_THRESH_RPS,
    )


def train_one(
    arch: str,
    ds: dict[str, np.ndarray],
    out_dir: Path,
    epochs: int = 28,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(ds["lengths"])
    n_val = max(2000, int(0.15 * n))
    n_train = n - n_val

    def make_ds(sl: slice) -> TensorDataset:
        return TensorDataset(
            torch.from_numpy(ds["features"][sl]),
            torch.from_numpy(ds["spin_rps"][sl]),
            torch.from_numpy(ds["vel_in"][sl]),
            torch.from_numpy(ds["bounce_off"][sl]),
        )

    train_loader = DataLoader(
        make_ds(slice(0, n_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        make_ds(slice(n_train, n)),
        batch_size=512,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    model = build_model(arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_score = 1e9
    best_metrics: dict = {}
    ckpt_path = out_dir / f"{arch}_best.pt"
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        steps = 0
        for feats, spin_rps, vel_in, bounce_off in train_loader:
            feats = feats.to(device, non_blocking=True)
            spin_rps = spin_rps.to(device, non_blocking=True)
            vel_in = vel_in.to(device, non_blocking=True)
            bounce_off = bounce_off.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(feats)
                loss, _ = compute_loss(out, spin_rps, vel_in, bounce_off)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach())
            steps += 1
        sched.step()

        if ep in (1, 5, 10, 15, 20, epochs) or ep % 4 == 0:
            metrics = evaluate(model, val_loader, device)
            score = metrics["mae_top_rps"] + 0.5 * metrics["mae_yaw_rps"]
            if score < best_score:
                best_score = score
                best_metrics = metrics
                torch.save(
                    dict(arch=arch, state_dict=model.state_dict(), metrics=metrics),
                    ckpt_path,
                )
            print(
                f"[{arch:5s} ep {ep:02d}/{epochs}] loss={running / max(1, steps):.3f} | "
                f"MAE(top/roll/yaw)={metrics['mae_top_rps']:4.1f}/{metrics['mae_roll_rps']:4.1f}/"
                f"{metrics['mae_yaw_rps']:4.1f} rps | "
                f"topF1={metrics['top_f1']:.3f} acc@70%={metrics['top_acc_at_70cov']:.3f} "
                f"sign>15={metrics['top_sign_acc_gt15']:.3f} | yawF1={metrics['yaw_f1']:.3f} | "
                f"velMed={metrics['vel_err_cm_s']:.0f}cm/s"
            )

    elapsed = time.perf_counter() - t0
    best_metrics["arch"] = arch
    best_metrics["params"] = n_params
    best_metrics["train_sec"] = round(elapsed, 1)
    best_metrics["ckpt"] = str(ckpt_path)
    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["bigru", "tcn", "both"], default="both")
    parser.add_argument("--samples", type=int, default=80_000)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parents[3] / "data" / "tools" / "spin_dl"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_path = out_dir / f"sim_{args.samples // 1000}k.npz"
    if ds_path.exists():
        print(f"Loading cached dataset {ds_path}...")
        ds = load_dataset(ds_path)
    else:
        print(f"Generating {args.samples} synthetic trajectories...")
        t0 = time.perf_counter()
        ds = generate_synthetic_dataset(args.samples, seed=args.seed)
        save_dataset(ds_path, ds)
        print(f"Saved {ds_path} in {time.perf_counter() - t0:.1f}s")

    archs = ["bigru", "tcn"] if args.arch == "both" else [args.arch]
    summary = {}
    for arch in archs:
        summary[arch] = train_one(arch, ds, out_dir, epochs=args.epochs)
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
