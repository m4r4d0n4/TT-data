"""Pure-NumPy 2D hitting-arm pose kinematics and 5-seed MLP spin fallback (Phase 2).

Used as a strict high-confidence cascade fallback behind ``spin_v2`` when ball trajectory
is occluded, short, or ambiguous (especially short/occluded serves). Requires zero video
decoding (reads 2D poses already stored in ``analysis.json``) and zero PyTorch runtime
(loads weights from ``data/tools/spin_dl/pose_spin.npz``).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

POSE_DIM = 36
MIN_CLASS_PROB = 0.55
MIN_REL_CONF = 0.85

_cache_lock = threading.Lock()
# Single-entry bounded cache: (path, (mtime_ns, size), model_or_None)
_cache_entry: tuple[Path, tuple[int, int], _PoseEnsemble | None] | None = None


@dataclass(frozen=True)
class _MemberWeights:
    w0: np.ndarray
    b0: np.ndarray
    ln0_w: np.ndarray
    ln0_b: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    ln1_w: np.ndarray
    ln1_b: np.ndarray
    w2: np.ndarray
    b2: np.ndarray


@dataclass(frozen=True)
class _PoseEnsemble:
    mean: np.ndarray  # (1, POSE_DIM)
    std: np.ndarray  # (1, POSE_DIM)
    members: tuple[_MemberWeights, ...]


def _interp_joint(
    track: list[tuple[float, list]], t_query: float, j_idx: int
) -> np.ndarray | None:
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
) -> np.ndarray | None:
    """Scale-normalized, handedness-invariant hitting-arm kinematics (36 dims), or None."""
    if len(track) < 3:
        return None
    scale_xy = np.array([width, height], dtype=float)

    def joint_px(t: float, idx: int) -> np.ndarray | None:
        p = _interp_joint(track, t, idx)
        return p * scale_xy if p is not None else None

    l_sh, r_sh = joint_px(t_hit, 5), joint_px(t_hit, 6)
    l_hip, r_hip = joint_px(t_hit, 11), joint_px(t_hit, 12)
    shoulders = [p for p in (l_sh, r_sh) if p is not None]
    hips = [p for p in (l_hip, r_hip) if p is not None]
    if not shoulders:
        return None
    sh_mid = np.mean(shoulders, axis=0)
    if hips:
        hip_mid = np.mean(hips, axis=0)
        torso_len = float(np.linalg.norm(hip_mid - sh_mid))
        center = 0.65 * sh_mid + 0.35 * hip_mid
    elif len(shoulders) == 2:
        torso_len = float(1.3 * np.linalg.norm(l_sh - r_sh))
        center = sh_mid
    else:
        return None
    torso_len = max(torso_len, 20.0)

    def arm_motion(w_idx: int) -> float:
        p0 = joint_px(t_hit - 0.12, w_idx)
        p1 = joint_px(t_hit, w_idx)
        p2 = joint_px(t_hit + 0.12, w_idx)
        if p0 is None or p1 is None or p2 is None:
            return -1.0
        return float(np.linalg.norm(p1 - p0) + np.linalg.norm(p2 - p1))

    m_right, m_left = arm_motion(10), arm_motion(9)
    if m_right < 0 and m_left < 0:
        return None
    is_right = m_right >= m_left
    w_idx, e_idx, s_idx = (10, 8, 6) if is_right else (9, 7, 5)
    off_w_idx, off_s_idx = (9, 5) if is_right else (10, 6)
    x_sign = 1.0 if is_right else -1.0

    def norm_pt(t: float, idx: int) -> np.ndarray:
        p = joint_px(t, idx)
        if p is None:
            return np.zeros(2, dtype=float)
        d = (p - center) / torso_len
        return np.array([d[0] * x_sign, d[1]], dtype=float)

    sample_ts = (-0.15, -0.09, -0.03, 0.03, 0.09, 0.15)
    wrists = np.array([norm_pt(t_hit + dt, w_idx) for dt in sample_ts])
    elbows = np.array([norm_pt(t_hit + dt, e_idx) for dt in sample_ts])
    off_w_hit = norm_pt(t_hit, off_w_idx)
    off_w_pre = norm_pt(t_hit - 0.15, off_w_idx)
    sh_hit = norm_pt(t_hit, s_idx)

    v_pre = (wrists[2] - wrists[0]) / 0.12
    v_contact = (wrists[3] - wrists[2]) / 0.06
    v_post = (wrists[5] - wrists[3]) / 0.12
    v_total = (wrists[5] - wrists[0]) / 0.30
    e_vel = (elbows[4] - elbows[1]) / 0.18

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

    vec = np.concatenate(
        [
            wrists.ravel(),
            v_pre,
            v_contact,
            v_post,
            v_total,
            e_vel,
            elbows[2],
            elbows[3],
            sh_hit,
            off_w_hit,
            off_w_hit - off_w_pre,
            np.array([ang_pre, ang_hit, ang_post, sh_rot]),
        ]
    )
    return np.clip(vec, -10.0, 10.0).astype(np.float32)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _silu(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -60.0, 60.0)
    return x / (1.0 + np.exp(-clipped))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _load_model(weights_path: Path) -> _PoseEnsemble | None:
    """Load optional pure-NumPy 5-seed pose ensemble; caches hits and failures (single entry)."""
    global _cache_entry
    try:
        st = weights_path.stat()
    except OSError:
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    with _cache_lock:
        if (
            _cache_entry is not None
            and _cache_entry[0] == weights_path
            and _cache_entry[1] == stamp
        ):
            return _cache_entry[2]

    ens: _PoseEnsemble | None = None
    try:
        with np.load(weights_path) as z:
            mean = np.asarray(z["mean"], dtype=np.float32).reshape(1, POSE_DIM)
            std = np.asarray(z["std"], dtype=np.float32).reshape(1, POSE_DIM)
            n_members = int(z["n_members"])
            members = []
            for k in range(n_members):
                p = f"m{k}_"
                w0 = np.asarray(z[f"{p}net.0.weight"], dtype=np.float32)
                b0 = np.asarray(z[f"{p}net.0.bias"], dtype=np.float32)
                ln0_w = np.asarray(z[f"{p}net.1.weight"], dtype=np.float32)
                ln0_b = np.asarray(z[f"{p}net.1.bias"], dtype=np.float32)
                w1 = np.asarray(z[f"{p}net.4.weight"], dtype=np.float32)
                b1 = np.asarray(z[f"{p}net.4.bias"], dtype=np.float32)
                ln1_w = np.asarray(z[f"{p}net.5.weight"], dtype=np.float32)
                ln1_b = np.asarray(z[f"{p}net.5.bias"], dtype=np.float32)
                w2 = np.asarray(z[f"{p}net.8.weight"], dtype=np.float32)
                b2 = np.asarray(z[f"{p}net.8.bias"], dtype=np.float32)
                if (
                    w0.ndim != 2
                    or w0.shape[1] != POSE_DIM
                    or w1.ndim != 2
                    or w1.shape[1] != w0.shape[0]
                    or w2.shape != (3, w1.shape[0])
                    or b0.shape != (w0.shape[0],)
                    or ln0_w.shape != (w0.shape[0],)
                    or ln0_b.shape != (w0.shape[0],)
                    or b1.shape != (w1.shape[0],)
                    or ln1_w.shape != (w1.shape[0],)
                    or ln1_b.shape != (w1.shape[0],)
                    or b2.shape != (3,)
                ):
                    raise ValueError("Mismatched pose ensemble weight shapes")
                members.append(
                    _MemberWeights(w0, b0, ln0_w, ln0_b, w1, b1, ln1_w, ln1_b, w2, b2)
                )
            if members:
                ens = _PoseEnsemble(mean=mean, std=std, members=tuple(members))
    except Exception:  # noqa: BLE001
        logger.warning("Could not load optional pose spin weights %s", weights_path)

    with _cache_lock:
        _cache_entry = (weights_path, stamp, ens)
    return ens


def has_model(weights_path: Path | None) -> bool:
    """Whether the optional 2D pose spin ensemble is loaded and ready."""
    return weights_path is not None and _load_model(weights_path) is not None


def predict_proba(features: np.ndarray, weights_path: Path | None) -> np.ndarray | None:
    """Predict ``(N, 3)`` probabilities ``[back, neutral, top]`` in pure NumPy."""
    if weights_path is None or len(features) == 0:
        return None
    ens = _load_model(weights_path)
    if ens is None:
        return None
    x = np.clip((np.asarray(features, dtype=np.float32) - ens.mean) / ens.std, -6.0, 6.0)
    probs = np.zeros((len(x), 3), dtype=np.float64)
    for m in ens.members:
        h = _silu(_layer_norm(x @ m.w0.T + m.b0, m.ln0_w, m.ln0_b))
        h = _silu(_layer_norm(h @ m.w1.T + m.b1, m.ln1_w, m.ln1_b))
        probs += _softmax(h @ m.w2.T + m.b2)
    return probs / len(ens.members)


def classify(probs: np.ndarray) -> str | None:
    """Strict 3-class gate: require high directional prob and dominance over the opposite spin."""
    p_back, _p_neu, p_top = float(probs[0]), float(probs[1]), float(probs[2])
    top_dir = max(p_back, p_top)
    rel = top_dir / max(p_back + p_top, 1e-6)
    if top_dir < MIN_CLASS_PROB or rel < MIN_REL_CONF:
        return None
    return "top" if p_top >= p_back else "back"


def estimate_many(
    features: list[np.ndarray], weights_path: Path | None
) -> list[str | None]:
    """Classify a batch of 36-dim hitting-arm feature vectors into ``'top' | 'back' | None``."""
    if not features:
        return []
    probs = predict_proba(np.stack(features, axis=0), weights_path)
    if probs is None:
        return [None] * len(features)
    return [classify(probs[i]) for i in range(len(features))]
