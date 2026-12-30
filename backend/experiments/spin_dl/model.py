"""Lightweight sequence models (BiGRU & TCN) for 3D spin estimation from canonical 3D rays.

Both models take canonical ray sequences ``(B, T, 10)`` and output:
  - ``spin_mean`` (B, 3) in rps: ``(w_top, w_roll, w_yaw)``
  - ``spin_std`` (B, 3) in rps: calibrated heteroscedastic 1-sigma uncertainty
  - ``vel_in`` (B, 3) in cm/s: bounce incoming velocity (warm-start for Hybrid solver)
  - ``bounce_off`` (B, 3): ``(dx_b cm, dy_b cm, dt_b s)`` bounce offset in canonical frame
  - ``top_logits`` (B, 3): ``[back, neutral, top]``
  - ``yaw_logits`` (B, 3): ``[right, neutral, left]``
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.spin_dl.sim import FEATURE_DIM

SPIN_SCALE = 50.0  # rps
VEL_SCALE = 500.0  # cm/s
BOUNCE_SCALES = (20.0, 20.0, 0.05)  # cm, cm, s
CLASS_THRESH_RPS = 12.0


def spin_to_class(values_rps: torch.Tensor, thresh: float = CLASS_THRESH_RPS) -> torch.Tensor:
    """Map continuous spin (rps) to 3-class index: 0=negative, 1=neutral, 2=positive."""
    cls = torch.ones_like(values_rps, dtype=torch.long)
    cls = torch.where(values_rps < -thresh, torch.zeros_like(cls), cls)
    cls = torch.where(values_rps > thresh, torch.full_like(cls, 2), cls)
    return cls


class PrePostAttentionPool(nn.Module):
    """Pool sequence separately over pre-bounce and post-bounce tokens, plus their difference."""

    def __init__(self, dim: int):
        super().__init__()
        self.score_pre = nn.Linear(dim, 1)
        self.score_post = nn.Linear(dim, 1)

    def _pool(self, h: torch.Tensor, mask: torch.Tensor, scorer: nn.Module) -> torch.Tensor:
        logits = scorer(h).squeeze(-1)
        logits = logits.masked_fill(~mask, -1e4)
        weights = torch.softmax(logits, dim=-1) * mask.float()
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.sum(h * (weights / denom).unsqueeze(-1), dim=1)

    def forward(self, h: torch.Tensor, valid: torch.Tensor, is_post: torch.Tensor) -> torch.Tensor:
        pre_mask = valid & (~is_post)
        post_mask = valid & is_post
        h_pre = self._pool(h, pre_mask, self.score_pre)
        h_post = self._pool(h, post_mask, self.score_post)
        return torch.cat([h_pre, h_post, h_post - h_pre], dim=-1)


class _SpinHeads(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.spin_mean = nn.Linear(hidden, 3)
        self.spin_log_std = nn.Linear(hidden, 3)
        self.vel_in = nn.Linear(hidden, 3)
        self.bounce_off = nn.Linear(hidden, 3)
        self.top_logits = nn.Linear(hidden, 3)
        self.yaw_logits = nn.Linear(hidden, 3)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.trunk(z)
        spin_mean_n = self.spin_mean(h)
        spin_log_std_n = self.spin_log_std(h).clamp(-4.0, 2.0)
        vel_n = self.vel_in(h)
        bounce_n = self.bounce_off(h)
        b_scales = h.new_tensor(BOUNCE_SCALES)
        return dict(
            spin_mean_n=spin_mean_n,
            spin_log_std_n=spin_log_std_n,
            spin_mean=spin_mean_n * SPIN_SCALE,
            spin_std=torch.exp(spin_log_std_n) * SPIN_SCALE,
            vel_in_n=vel_n,
            vel_in=vel_n * VEL_SCALE,
            bounce_off_n=bounce_n,
            bounce_off=bounce_n * b_scales,
            top_logits=self.top_logits(h),
            yaw_logits=self.yaw_logits(h),
        )


class SpinBiGRU(nn.Module):
    """2-layer Bidirectional GRU + pre/post bounce attention pooling (~120K params)."""

    def __init__(self, in_dim: int = FEATURE_DIM, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRU(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=0.05
        )
        self.pool = PrePostAttentionPool(hidden * 2)
        self.heads = _SpinHeads(hidden * 6, hidden=128)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        valid = x[..., 9] > 0.5
        is_post = x[..., 7] > 0.5
        h = self.embed(x) * valid.unsqueeze(-1).float()
        h, _ = self.gru(h)
        pooled = self.pool(h, valid, is_post)
        return self.heads(pooled)


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.norm1(self.conv1(h))) * mask
        out = self.norm2(self.conv2(out)) * mask
        return F.silu(h + out) * mask


class SpinTCN(nn.Module):
    """4-block dilated residual TCN + pre/post bounce attention pooling (~190K params)."""

    def __init__(self, in_dim: int = FEATURE_DIM, channels: int = 96):
        super().__init__()
        self.stem = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.blocks = nn.ModuleList([_TCNBlock(channels, d) for d in (1, 2, 4, 8)])
        self.pool = PrePostAttentionPool(channels)
        self.heads = _SpinHeads(channels * 3, hidden=128)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        valid = x[..., 9] > 0.5
        is_post = x[..., 7] > 0.5
        mask = valid.unsqueeze(1).float()  # (B, 1, T)
        h = self.stem(x.transpose(1, 2)) * mask
        for block in self.blocks:
            h = block(h, mask)
        pooled = self.pool(h.transpose(1, 2), valid, is_post)
        return self.heads(pooled)


def compute_loss(
    out: dict[str, torch.Tensor],
    spin_rps: torch.Tensor,
    vel_in: torch.Tensor,
    bounce_off: torch.Tensor,
    beta_nll: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Multi-task Beta-NLL (spin) + Huber (kinematics) + CrossEntropy (top/yaw classes)."""
    target_spin_n = spin_rps / SPIN_SCALE
    mu = out["spin_mean_n"]
    log_std = out["spin_log_std_n"]
    var = torch.exp(2.0 * log_std)
    nll = 0.5 * ((target_spin_n - mu) ** 2 / var + 2.0 * log_std)
    # Beta-NLL weighting (Seitzer et al. 2022) stabilizes heteroscedastic variance learning
    if beta_nll > 0.0:
        nll = nll * (var.detach() ** beta_nll)
    loss_spin = nll.mean()

    loss_vel = F.smooth_l1_loss(out["vel_in_n"], vel_in / VEL_SCALE)
    b_scales = bounce_off.new_tensor(BOUNCE_SCALES)
    loss_bounce = F.smooth_l1_loss(out["bounce_off_n"], bounce_off / b_scales)

    top_tgt = spin_to_class(spin_rps[:, 0])
    yaw_tgt = spin_to_class(spin_rps[:, 2])
    loss_cls = F.cross_entropy(out["top_logits"], top_tgt) + F.cross_entropy(
        out["yaw_logits"], yaw_tgt
    )

    total = loss_spin + 0.6 * loss_cls + 0.5 * loss_vel + 0.3 * loss_bounce
    parts = dict(
        total=float(total.detach()),
        spin=float(loss_spin.detach()),
        cls=float(loss_cls.detach()),
        vel=float(loss_vel.detach()),
    )
    return total, parts


def build_model(arch: str) -> nn.Module:
    if arch == "bigru":
        return SpinBiGRU()
    if arch == "tcn":
        return SpinTCN()
    raise ValueError(f"Unknown arch: {arch}")
