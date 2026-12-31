"""Weekly personalized table-tennis Coach engine with Bayesian before->after progress tracking.

Aggregates recurring match weaknesses across the user's non-Pro matches, maps each pattern
to a concrete club drill with an SVG court-diagram spec, persists active drills and logged
practice sessions in ``data/training_plan.json``, and measures real match-to-match improvement
using an exact Beta-Binomial posterior (pure NumPy + stdlib, zero extra dependencies).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tt_data.pipeline.calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM

logger = logging.getLogger(__name__)

PLAN_VERSION = 1
MAX_ACTIVE_DRILLS = 3
MIN_AFTER_MATCHES = 2
MIN_AFTER_OPPS = 15
PROB_IMPROVED = 0.80
PROB_TRENDING = 0.60


class DrillNotFoundError(LookupError):
    """Raised when a requested drill id is not in the active training plan."""


class PlanFullError(ValueError):
    """Raised when all drill slots are pinned and a new drill cannot be added."""


def _iso_week() -> str:
    now = datetime.now(UTC)
    iso = now.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _is_pro_match(name: str) -> bool:
    return (name or "").strip().lower().startswith("pro")


def drill_key(pattern_id: str, meta: dict | None = None) -> str:
    if pattern_id == "ball_zone":
        row = str((meta or {}).get("row") or "long")
        col = str((meta or {}).get("col") or "center")
        return f"ball_zone:{row}:{col}"
    return pattern_id


def _beta_log_pdf(grid: np.ndarray, a: float, b: float) -> np.ndarray:
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return log_norm + (a - 1.0) * np.log(grid) + (b - 1.0) * np.log(1.0 - grid)


def _beta_ci80(a: float, b: float) -> tuple[float, float]:
    grid = np.linspace(0.002, 0.998, 250)
    lp = _beta_log_pdf(grid, a, b)
    p = np.exp(lp - np.max(lp))
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    lo = float(grid[int(np.searchsorted(cdf, 0.10))])
    hi = float(grid[min(len(grid) - 1, int(np.searchsorted(cdf, 0.90)))])
    return round(lo, 3), round(hi, 3)


def bayesian_progress(
    before_ok: int,
    before_n: int,
    after_ok: int,
    after_n: int,
    after_matches: int,
) -> dict:
    """Compute Beta-Binomial P(after > before) with credible intervals and anti-noise gates."""
    a0, b0 = 2.0 + max(0, before_ok), 2.0 + max(0, before_n - before_ok)
    a1, b1 = 2.0 + max(0, after_ok), 2.0 + max(0, after_n - after_ok)
    before_rate = round(before_ok / before_n, 3) if before_n > 0 else None
    after_rate = round(after_ok / after_n, 3) if after_n > 0 else None
    before_ci = _beta_ci80(a0, b0) if before_n > 0 else None
    after_ci = _beta_ci80(a1, b1) if after_n > 0 else None

    if before_n <= 0 or after_matches < MIN_AFTER_MATCHES or after_n < MIN_AFTER_OPPS:
        return dict(
            status="collecting",
            before_ok=before_ok,
            before_n=before_n,
            before_rate=before_rate,
            before_ci=before_ci,
            after_ok=after_ok,
            after_n=after_n,
            after_rate=after_rate,
            after_ci=after_ci,
            after_matches=after_matches,
            min_matches=MIN_AFTER_MATCHES,
            min_opps=MIN_AFTER_OPPS,
            prob_improved=None,
        )

    # Exact 2D grid integration over (p0, p1) in (0, 1)^2
    g = np.linspace(0.005, 0.995, 160)
    p0 = np.exp(_beta_log_pdf(g, a0, b0) - np.max(_beta_log_pdf(g, a0, b0)))
    p0 /= p0.sum()
    p1 = np.exp(_beta_log_pdf(g, a1, b1) - np.max(_beta_log_pdf(g, a1, b1)))
    p1 /= p1.sum()
    # P(p1 > p0) = sum_i p0[i] * sum_{j > i} p1[j]
    tail_p1 = np.cumsum(p1[::-1])[::-1] - p1
    prob = float(np.clip(np.dot(p0, tail_p1), 0.0, 1.0))

    delta = (after_ok / after_n) - (before_ok / before_n)
    if prob >= PROB_IMPROVED and delta >= 0.03:
        status = "improved"
    elif prob >= PROB_TRENDING and delta > 0.0:
        status = "trending"
    else:
        status = "steady"

    return dict(
        status=status,
        before_ok=before_ok,
        before_n=before_n,
        before_rate=before_rate,
        before_ci=before_ci,
        after_ok=after_ok,
        after_n=after_n,
        after_rate=after_rate,
        after_ci=after_ci,
        after_matches=after_matches,
        min_matches=MIN_AFTER_MATCHES,
        min_opps=MIN_AFTER_OPPS,
        prob_improved=round(prob, 3),
    )


def extract_pattern_metric(
    rep: dict, pattern_id: str, meta: dict | None = None
) -> tuple[int, int, list[int]]:
    """Return ``(ok_count, total_count, error_rally_indices)`` for a pattern on one match report."""
    opening = rep.get("opening") or {}
    srv = opening.get("serve") or {}
    rcv = opening.get("receive") or {}
    thd = opening.get("third") or {}
    rallies = rep.get("rallies") or []
    shots = rep.get("shots") or []

    def _from_won(b: dict) -> tuple[int, int, list[int]]:
        return int(b.get("won") or 0), int(b.get("n") or 0), list(b.get("lost_rallies") or [])

    def _from_err(b: dict) -> tuple[int, int, list[int]]:
        n = int(b.get("n") or 0)
        err = int(b.get("errors") or 0)
        return max(0, n - err), n, list(b.get("error_rallies") or [])

    if pattern_id == "serve_long":
        return _from_won((srv.get("by_depth") or {}).get("long") or {})
    if pattern_id == "serve_short":
        return _from_won((srv.get("by_depth") or {}).get("short") or {})
    if pattern_id == "serve_faults":
        n = int(srv.get("n") or 0)
        fl = srv.get("faults") or {}
        fn = int(fl.get("n") or 0)
        return max(0, n - fn), n, list(fl.get("rallies") or [])
    if pattern_id == "serve_overall":
        return _from_won(srv)

    if pattern_id == "receive_direct_errors":
        n = int(rcv.get("n") or 0)
        de = rcv.get("direct_errors") or {}
        dn = int(de.get("n") or 0)
        return max(0, n - dn), n, list(de.get("rallies") or [])
    if pattern_id == "receive_err_vs_short":
        return _from_err((rcv.get("vs_depth") or {}).get("short") or {})
    if pattern_id == "receive_err_vs_long":
        return _from_err((rcv.get("vs_depth") or {}).get("long") or {})
    if pattern_id == "receive_vs_short":
        return _from_won((rcv.get("vs_depth") or {}).get("short") or {})
    if pattern_id == "receive_vs_long":
        return _from_won((rcv.get("vs_depth") or {}).get("long") or {})
    if pattern_id == "receive_err_vs_back":
        return _from_err((rcv.get("vs_spin") or {}).get("back") or {})
    if pattern_id == "receive_err_vs_top":
        return _from_err((rcv.get("vs_spin") or {}).get("top") or {})
    if pattern_id == "receive_return_long":
        return _from_won((rcv.get("return_depth") or {}).get("long") or {})
    if pattern_id == "receive_return_short":
        return _from_won((rcv.get("return_depth") or {}).get("short") or {})
    if pattern_id == "receive_overall":
        return _from_won(rcv)

    if pattern_id == "third_errors":
        return _from_err(thd)
    if pattern_id == "third_forehand_errors":
        return _from_err((thd.get("by_kind") or {}).get("forehand") or {})
    if pattern_id == "third_backhand_errors":
        return _from_err((thd.get("by_kind") or {}).get("backhand") or {})

    if pattern_id == "long_rallies":
        won = 0
        total = 0
        lost_ids: list[int] = []
        for idx, r in enumerate(rallies):
            if r.get("phase") == "long" and r.get("winner") in ("me", "rival"):
                total += 1
                if r["winner"] == "me":
                    won += 1
                else:
                    lost_ids.append(idx)
        return won, total, lost_ids

    if pattern_id in ("stroke_forehand", "stroke_backhand"):
        kind = "forehand" if pattern_id == "stroke_forehand" else "backhand"
        ok = 0
        total = 0
        err_ids: list[int] = []
        for s in shots:
            if s.get("mine") and s.get("kind") == kind and s.get("ends"):
                total += 1
                if s["ends"] == "in":
                    ok += 1
                elif s.get("rally") is not None:
                    err_ids.append(int(s["rally"]))
        return ok, total, list(dict.fromkeys(err_ids))

    if pattern_id in ("net_misses", "out_misses"):
        bad_end = "net" if pattern_id == "net_misses" else "out"
        ok = 0
        total = 0
        err_ids = []
        for s in shots:
            if s.get("mine") and s.get("ends"):
                total += 1
                if s["ends"] == bad_end:
                    if s.get("rally") is not None:
                        err_ids.append(int(s["rally"]))
                else:
                    ok += 1
        return ok, total, list(dict.fromkeys(err_ids))

    if pattern_id == "ball_zone":
        want_row = (meta or {}).get("row", "long")
        want_col = (meta or {}).get("col", "center")
        rows = ("short", "mid", "long")
        cols = ("left", "center", "right")
        half_len = TABLE_LENGTH_CM * 0.5
        ok = 0
        total = 0
        err_ids = []
        for i, s in enumerate(shots):
            if s.get("mine") or not s.get("land") or len(s["land"]) < 2:
                continue
            lx, ly = float(s["land"][0]), float(s["land"][1])
            c_idx = min(2, max(0, int((TABLE_WIDTH_CM - lx) / (TABLE_WIDTH_CM / 3.0))))
            r_idx = min(2, max(0, int(ly / (half_len / 3.0))))
            if rows[r_idx] != want_row or cols[c_idx] != want_col:
                continue
            total += 1
            nxt = (
                shots[i + 1]
                if i + 1 < len(shots) and shots[i + 1].get("rally") == s.get("rally")
                else None
            )
            missed = nxt is None or (nxt.get("mine") and nxt.get("ends") in ("net", "out"))
            if missed:
                if s.get("rally") is not None:
                    err_ids.append(int(s["rally"]))
            else:
                ok += 1
        return ok, total, list(dict.fromkeys(err_ids))

    if pattern_id in (
        "spin_back_open",
        "spin_back_lift_win",
        "spin_back_control",
        "spin_top_control",
    ):
        sr = rep.get("spin_response") or {}
        if pattern_id == "spin_top_control":
            vt = sr.get("vs_top") or {}
            total = int(vt.get("n") or 0)
            miss = vt.get("miss") or {}
            mn = int(miss.get("n") or 0)
            return max(0, total - mn), total, list(miss.get("rallies") or [])
        vb = sr.get("vs_back") or {}
        b_top = vb.get("top") or {}
        b_back = vb.get("back") or {}
        b_miss = vb.get("miss") or {}
        if pattern_id == "spin_back_open":
            top_n = int(b_top.get("n") or 0)
            back_n = int(b_back.get("n") or 0)
            top_set = set(b_top.get("rallies") or [])
            pure_back = [ri for ri in (b_back.get("rallies") or []) if ri not in top_set]
            return top_n, top_n + back_n, pure_back or list(b_back.get("rallies") or [])
        if pattern_id == "spin_back_lift_win":
            won = int(b_top.get("rallies_won") or 0)
            scored = int(b_top.get("rallies_scored") or 0)
            lost_lifts = [
                ri
                for ri in (b_top.get("rallies") or [])
                if isinstance(ri, int)
                and 0 <= ri < len(rallies)
                and rallies[ri].get("winner") == "rival"
            ]
            return won, scored, lost_lifts
        total = int(vb.get("n") or 0)
        mn = int(b_miss.get("n") or 0)
        return max(0, total - mn), total, list(b_miss.get("rallies") or [])

    return 0, 0, []


_EN_COPY: dict[str, dict[str, Any]] = {
    "serve_long": dict(
        title="Short serve + surprise long",
        focus_short="your long serve",
        prescription="3 sets × 10 serves",
        target_label="Target: ≥ 8/10 short double-bounce or low surprise long",
        how_to=[
            "Mix 2 short serves (second bounce on table) with 1 fast low serve to the elbow.",
            "Keep the long serve low to deny an easy 2nd-ball attack.",
        ],
        note="Short 2nd bounce",
    ),
    "serve_short": dict(
        title="Low double-bounce short serve",
        focus_short="your short serve",
        prescription="3 sets × 10 serves",
        target_label="Target: ≥ 8/10 tight low double-bounce serves",
        how_to=[
            "Land the first bounce near your baseline to absorb speed and keep height low.",
            "Aim toward middle-forehand to limit direct flicks.",
        ],
        note="Low double bounce",
    ),
    "serve_faults": dict(
        title="Clean serve under pressure",
        focus_short="serve faults",
        prescription="3 sets × 12 serves",
        target_label="Target: 11/12 fault-free serves",
        how_to=[
            "Keep a consistent vertical toss height and contact near hip level.",
            "Prioritize 100% clean contact on key points before adding heavy spin.",
        ],
        note="Safe target zone",
    ),
    "serve_overall": dict(
        title="Serve + 3rd-ball readiness",
        focus_short="initiative on serve",
        prescription="3 sets × 10 points",
        target_label="Target: ≥ 7/10 balanced into the 3rd ball",
        how_to=[
            "After serving short to middle/backhand, recover half a step immediately.",
            "Commit beforehand to opening forehand or backhand on any long return.",
        ],
        note="Set up 3rd ball",
    ),
    "receive_direct_errors": dict(
        title="Safe receive reading the racket",
        focus_short="direct receive errors",
        prescription="3 sets × 10 returns",
        target_label="Target: ≥ 8/10 clean returns on table",
        how_to=[
            "Track the server's racket angle at contact to separate backspin from topspin.",
            "Land the first touch solidly to the deep middle before chasing wide angles.",
        ],
        note="Safe deep middle",
    ),
    "receive_err_vs_short": dict(
        title="Active receive vs short serve",
        focus_short="returning short serves",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 tight short touches or low pushes",
        how_to=[
            "Step in quickly under the table as soon as you read a short bounce.",
            "Mix tight short touches near the net with deep pushes to the elbow.",
        ],
        note="Tight short touch",
    ),
    "receive_vs_short": dict(
        title="Neutralize 3rd ball vs short serve",
        focus_short="short-serve returns",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 7/10 returns that deny an easy 3rd ball",
        how_to=[
            "Push deep and low into the elbow or backhand to take away opening angles.",
            "Flick with control whenever the serve pops up slightly.",
        ],
        note="Deep to elbow",
    ),
    "receive_err_vs_long": dict(
        title="Steady return vs long serve",
        focus_short="returning long serves",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 deep returns on table",
        how_to=[
            "Hold half a step deeper in ready stance so fast serves don't jam you.",
            "Block or open with a smooth high-arc topspin to the middle-backhand.",
        ],
        note="Smooth opening spin",
    ),
    "receive_vs_long": dict(
        title="Counter-pressure vs long serve",
        focus_short="long opponent serves",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 7/10 proactive deep returns",
        how_to=[
            "Anticipate fast long serves with weight loaded on your back foot.",
            "Return deep to corners or body to rush the server's 3rd ball.",
        ],
        note="Deep to corner",
    ),
    "receive_err_vs_back": dict(
        title="Reading & returning backspin serves",
        focus_short="backspin returns",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 clean returns vs backspin",
        how_to=[
            "Open the racket angle slightly and follow forward smoothly without stopping.",
            "Combine deep pushes with gentle spinny loops whenever the ball goes long.",
        ],
        note="Open racket + follow",
    ),
    "receive_err_vs_top": dict(
        title="Control vs topspin / side serves",
        focus_short="topspin returns",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 low blocks or counters",
        how_to=[
            "Close the racket face and contact over the top of the ball right off the bounce.",
            "Aim toward the middle of the table to absorb lateral sidespin drift.",
        ],
        note="Closed face to middle",
    ),
    "receive_return_long": dict(
        title="Low deep returns to the corners",
        focus_short="your long returns",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 low deep returns to corner or elbow",
        how_to=[
            "Avoid medium-height long returns down the middle: aim to elbow or deep corner.",
            "Mix 1 short drop return every 3 balls to disrupt their rhythm.",
        ],
        note="Low to corner",
    ),
    "receive_return_short": dict(
        title="Tight short touch near the net",
        focus_short="your short returns",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 low double-bounce drops",
        how_to=[
            "Take the ball early on the rise with a relaxed wrist.",
            "Cushion the contact instead of pushing forward so the ball stays low.",
        ],
        note="Cushion off bounce",
    ),
    "receive_overall": dict(
        title="Solid receive + 4th ball",
        focus_short="your receive game",
        prescription="3 sets × 10 points",
        target_label="Target: ≥ 7/10 solid returns + placement",
        how_to=[
            "Play practice points starting on receive focused on landing the first two shots.",
            "Target the opponent's elbow to force an awkward opening attack.",
        ],
        note="Firm first touch",
    ),
    "third_errors": dict(
        title="Safe spinny 3rd-ball opening",
        focus_short="your 3rd ball",
        prescription="3 sets × 10 sequences",
        target_label="Target: ≥ 8/10 spinny 3rd balls on table",
        how_to=[
            "Serve short, recover your feet early, and prioritize spin over raw power on 3rd ball.",
            "Aim to a safe wide target (backhand/middle) before accelerating on the 5th ball.",
        ],
        note="Spin before power",
    ),
    "third_forehand_errors": dict(
        title="Spinny forehand 3rd-ball attack",
        focus_short="forehand 3rd ball",
        prescription="3 sets × 10 sequences",
        target_label="Target: ≥ 8/10 forehand openings on table",
        how_to=[
            "Serve short and pivot early to strike the 3rd ball out in front.",
            "Use a high-arc topspin opening against backspin returns.",
        ],
        note="High-arc topspin",
    ),
    "third_backhand_errors": dict(
        title="Controlled backhand 3rd ball",
        focus_short="backhand 3rd ball",
        prescription="3 sets × 10 sequences",
        target_label="Target: ≥ 8/10 backhand openings on table",
        how_to=[
            "Keep the elbow forward and accelerate the wrist upward to lift backspin.",
            "Direct the opening backhand cross-court deep before going down the line.",
        ],
        note="Cross-court spin",
    ),
    "long_rallies": dict(
        title="Consistency in long rallies",
        focus_short="long rallies",
        prescription="3 sets × 10 rallies",
        target_label="Target: ≥ 7/10 sequences of 6+ clean shots",
        how_to=[
            "Keep active cross-court rallies with margin and always recover to center.",
            "Wait for a shorter or higher ball before changing direction to finish.",
        ],
        note="Steady + switch",
    ),
    "stroke_forehand": dict(
        title="Balanced forehand consistency",
        focus_short="forehand errors",
        prescription="3 sets × 12 balls",
        target_label="Target: ≥ 10/12 clean forehands on table",
        how_to=[
            "Alternate 1 forehand from middle and 1 from the wide forehand side.",
            "Transfer weight forward with your legs before accelerating the forearm.",
        ],
        note="Balanced forehand",
    ),
    "stroke_backhand": dict(
        title="Compact backhand & active block",
        focus_short="backhand errors",
        prescription="3 sets × 12 balls",
        target_label="Target: ≥ 10/12 consistent backhands",
        how_to=[
            "Shorten your backswing and strike out in front of your chest.",
            "Aim deep cross-court with solid net clearance first.",
        ],
        note="Compact stroke",
    ),
    "net_misses": dict(
        title="Lifting backspin with net clearance",
        focus_short="net misses",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 clean balls over the net",
        how_to=[
            "Bend your knees slightly more and brush upward against backspin.",
            "Aim for generous net clearance before increasing pace.",
        ],
        note="More arc over net",
    ),
    "out_misses": dict(
        title="Trajectory control (avoiding long misses)",
        focus_short="out-of-bounds misses",
        prescription="3 sets × 10 balls",
        target_label="Target: ≥ 8/10 attacks landing in the back third",
        how_to=[
            "Close the racket angle slightly and brush forward-upward for topspin dip.",
            "Strike near the top of the bounce so the ball drops inside the baseline.",
        ],
        note="Close face & brush",
    ),
    "spin_back_open": dict(
        title="First-ball opening against backspin",
        focus_short="opening against backspin",
        prescription="3 sets × 10 backspin balls",
        target_label="Target: ≥ 8/10 spinny openings instead of pushing back",
        how_to=[
            "Have a partner feed long backspin to forehand or backhand and commit to lifting.",
            "Prioritize heavy brushing arc over raw speed so you take the initiative early.",
        ],
        note="Lift & take initiative",
    ),
    "spin_back_lift_win": dict(
        title="Safe high-spin opening + follow-up",
        focus_short="your opening against backspin",
        prescription="3 sets × 10 sequences",
        target_label="Target: ≥ 7/10 controlled openings + ready for next block",
        how_to=[
            "Open backspin with heavy topspin to the opponent's elbow or backhand, not the edge.",
            "Recover immediately after brushing so you win the next ball instead of rushing.",
        ],
        note="Spin opening + recover",
    ),
    "spin_back_control": dict(
        title="Clean control against backspin",
        focus_short="returning backspin",
        prescription="3 sets × 12 backspin balls",
        target_label="Target: ≥ 10/12 low pushes or safe lifts on table",
        how_to=[
            "Read the incoming spin early: brush up to lift, or open the face to push low.",
            "Keep the ball away from the top of the net and avoid popping it high.",
        ],
        note="Read spin & stay low",
    ),
    "spin_top_control": dict(
        title="Active block & counter against topspin",
        focus_short="controlling topspin",
        prescription="3 sets × 12 topspin balls",
        target_label="Target: ≥ 10/12 controlled blocks deep on table",
        how_to=[
            "Meet the ball early off the bounce with a slightly closed racket face.",
            "Absorb pace with relaxed fingers and redirect to the open corner or elbow.",
        ],
        note="Closed face off bounce",
    ),
}


def drill_spec(pattern_id: str, meta: dict | None = None, lang: str = "es") -> dict:
    """Return coach copy, prescription, target, and animated SVG court diagram for a pattern."""
    es = not str(lang).lower().startswith("en")
    # Court diagram coordinates are normalized [0..1] x [0..1]:
    # x: 0=your left .. 1=your right; y: 0=opponent end .. 0.5=net .. 1=your end.
    specs: dict[str, dict[str, Any]] = {
        "serve_long": dict(
            title="Saque corto + sorpresa larga",
            focus_short="el saque largo",
            prescription="3 series × 10 saques",
            target_label="Objetivo: ≥ 8/10 con 2.º bote corto o sorpresa baja",
            target_hits=8,
            target_total=10,
            how_to=[
                "Alterna 2 saques cortos (2.º bote en mesa) con 1 saque rápido largo al codo.",
                "Busca que el saque largo entre bajo para evitar el ataque cómodo en 2.ª bola.",
            ],
            diagram=dict(
                mode="serve",
                from_pt=[0.22, 0.96],
                bounce_1=[0.36, 0.72],
                bounce_2=[0.56, 0.34],
                target_zone=[0.35, 0.22, 0.72, 0.45],
                spin="back",
                note="2.º bote corto",
            ),
        ),
        "serve_short": dict(
            title="Saque corto rasante a dos botes",
            focus_short="el saque corto",
            prescription="3 series × 10 saques",
            target_label="Objetivo: ≥ 8/10 con doble bote bajo",
            target_hits=8,
            target_total=10,
            how_to=[
                "Bota cerca de tu línea de fondo para amortiguar el vuelo y bajar la altura.",
                "Colócala al centro-derecha rival para dificultar el flip directo.",
            ],
            diagram=dict(
                mode="serve",
                from_pt=[0.22, 0.96],
                bounce_1=[0.42, 0.74],
                bounce_2=[0.55, 0.33],
                target_zone=[0.38, 0.24, 0.70, 0.44],
                spin="back",
                note="Doble bote bajo",
            ),
        ),
        "serve_faults": dict(
            title="Saque seguro bajo presión",
            focus_short="las faltas de saque",
            prescription="3 series × 12 saques",
            target_label="Objetivo: 11/12 saques limpios sin falta",
            target_hits=11,
            target_total=12,
            how_to=[
                "Lanza siempre a la misma altura vertical y contacta cerca de la cadera.",
                "Prioriza 100 % de regularidad en los puntos clave antes de forzar efecto extremo.",
            ],
            diagram=dict(
                mode="serve",
                from_pt=[0.25, 0.96],
                bounce_1=[0.45, 0.74],
                bounce_2=[0.62, 0.26],
                target_zone=[0.35, 0.14, 0.80, 0.42],
                spin="neutral",
                note="Zona segura",
            ),
        ),
        "serve_overall": dict(
            title="Saque + intención de 3.ª bola",
            focus_short="la iniciativa con tu saque",
            prescription="3 series × 10 puntos",
            target_label="Objetivo: ≥ 7/10 llegando equilibrado a 3.ª bola",
            target_hits=7,
            target_total=10,
            how_to=[
                "Tras sacar corto al centro-revés, recupera inmediatamente medio paso atrás.",
                "Decide de antemano si abres de derecha o revés sobre el resto largo.",
            ],
            diagram=dict(
                mode="serve",
                from_pt=[0.24, 0.96],
                bounce_1=[0.40, 0.73],
                bounce_2=[0.52, 0.32],
                target_zone=[0.32, 0.22, 0.68, 0.44],
                spin="back",
                note="Prepara 3.ª bola",
            ),
        ),
        "receive_direct_errors": dict(
            title="Resto seguro leyendo la pala",
            focus_short="los fallos directos al resto",
            prescription="3 series × 10 restos",
            target_label="Objetivo: ≥ 8/10 restos dentro de mesa",
            target_hits=8,
            target_total=10,
            how_to=[
                "Fija la mirada en el contacto de la pala rival para leer cortado vs liftado.",
                "Asegura el primer toque al centro-fondo antes de buscar ángulos extremos.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.74, 0.04],
                bounce_1=[0.52, 0.68],
                bounce_2=[0.50, 0.18],
                target_zone=[0.30, 0.06, 0.70, 0.32],
                spin="neutral",
                note="Resto seguro al centro",
            ),
        ),
        "receive_err_vs_short": dict(
            title="Resto activo ante saque corto",
            focus_short="el resto ante saque corto",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 dejadas cortas o empujes bajos",
            target_hits=8,
            target_total=10,
            how_to=[
                "Entra con el pie derecho debajo de la mesa nada más detectar el saque corto.",
                "Alterna dejada corta cerca de la red y empuje profundo al codo rival.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.76, 0.04],
                bounce_1=[0.56, 0.64],
                bounce_2=[0.46, 0.34],
                target_zone=[0.28, 0.22, 0.66, 0.44],
                spin="back",
                note="Dejada corta baja",
            ),
        ),
        "receive_vs_short": dict(
            title="Neutraliza la 3.ª bola tras saque corto",
            focus_short="el resto corto",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 7/10 restos que impidan ataque rival",
            target_hits=7,
            target_total=10,
            how_to=[
                "Empuja largo y rasante al codo o revés rival para quitarle ángulo de apertura.",
                "Si la bola sube ligeramente, entra con flip controlado sobre la mesa.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.75, 0.04],
                bounce_1=[0.55, 0.65],
                bounce_2=[0.44, 0.14],
                target_zone=[0.24, 0.05, 0.62, 0.26],
                spin="back",
                note="Profundo al codo",
            ),
        ),
        "receive_err_vs_long": dict(
            title="Resto firme ante saque largo",
            focus_short="el resto ante saque largo",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 devoluciones profundas",
            target_hits=8,
            target_total=10,
            how_to=[
                "Mantén medio paso de margen en espera para no quedarte encimado en el rápido.",
                "Bloquea o abre con topspin suave y mucho arco hacia el centro-revés.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.74, 0.04],
                bounce_1=[0.28, 0.88],
                bounce_2=[0.32, 0.16],
                target_zone=[0.14, 0.05, 0.56, 0.28],
                spin="top",
                note="Topspin suave seguro",
            ),
        ),
        "receive_vs_long": dict(
            title="Contraataque ante saque largo",
            focus_short="el saque largo rival",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 7/10 restos profundos con iniciativa",
            target_hits=7,
            target_total=10,
            how_to=[
                "Anticipa el saque largo rápido cargando peso en la pierna trasera.",
                "Devuelve profundo a las esquinas o al cuerpo para quitar tiempo al rival.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.74, 0.04],
                bounce_1=[0.26, 0.88],
                bounce_2=[0.72, 0.15],
                target_zone=[0.52, 0.05, 0.88, 0.28],
                spin="top",
                note="Profundo a esquina",
            ),
        ),
        "receive_err_vs_back": dict(
            title="Lectura y resto ante saque cortado",
            focus_short="el resto ante bola cortada",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 restos limpios sobre cortado",
            target_hits=8,
            target_total=10,
            how_to=[
                "Abre ligeramente la cara de la pala y acompaña hacia delante sin frenar el brazo.",
                "Combina empuje profundo con apertura suave de topspin cuando el bote salga largo.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.72, 0.04],
                bounce_1=[0.46, 0.72],
                bounce_2=[0.36, 0.18],
                target_zone=[0.18, 0.06, 0.58, 0.30],
                spin="back",
                note="Pala abierta + acompañamiento",
            ),
        ),
        "receive_err_vs_top": dict(
            title="Control ante saque liftado / lateral",
            focus_short="el resto ante bola liftada",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 bloqueos o contraataques bajos",
            target_hits=8,
            target_total=10,
            how_to=[
                "Cierra la pala y contacta la parte superior de la bola justo tras el bote.",
                "Apunta al centro de la mesa para compensar el desvío lateral.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.72, 0.04],
                bounce_1=[0.42, 0.82],
                bounce_2=[0.50, 0.18],
                target_zone=[0.32, 0.06, 0.68, 0.30],
                spin="top",
                note="Pala cerrada al centro",
            ),
        ),
        "receive_return_long": dict(
            title="Resto largo bajo a las esquinas",
            focus_short="tus restos largos",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 restos largos bajos a esquina o codo",
            target_hits=8,
            target_total=10,
            how_to=[
                "Evita dejar el resto largo en el centro a media altura: busca codo o esquina.",
                "Alterna con 1 dejada corta cada 3 bolas para romper el ritmo rival.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.70, 0.04],
                bounce_1=[0.52, 0.70],
                bounce_2=[0.22, 0.12],
                target_zone=[0.08, 0.04, 0.42, 0.24],
                spin="back",
                note="Bajo a la esquina",
            ),
        ),
        "receive_return_short": dict(
            title="Toque corto pegado a la red",
            focus_short="tus restos cortos",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 dejadas bajas de doble bote",
            target_hits=8,
            target_total=10,
            how_to=[
                "Contacta la bola en subida nada más botar con la muñeca suelta.",
                "Amortigua el impacto en lugar de empujar para que no se levante sobre la red.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.72, 0.04],
                bounce_1=[0.58, 0.64],
                bounce_2=[0.56, 0.36],
                target_zone=[0.36, 0.26, 0.74, 0.46],
                spin="back",
                note="Amortiguar en subida",
            ),
        ),
        "receive_overall": dict(
            title="Sólido al resto + 4.ª bola",
            focus_short="tu juego al resto",
            prescription="3 series × 10 puntos",
            target_label="Objetivo: ≥ 7/10 restos seguros + colocación",
            target_hits=7,
            target_total=10,
            how_to=[
                "Juega puntos empezando al resto con el objetivo de meter las dos primeras bolas.",
                "Coloca al codo del rival para forzar su primer ataque incómodo.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.74, 0.04],
                bounce_1=[0.48, 0.74],
                bounce_2=[0.50, 0.16],
                target_zone=[0.30, 0.06, 0.70, 0.28],
                spin="neutral",
                note="Primer toque firme",
            ),
        ),
        "third_errors": dict(
            title="Apertura segura en 3.ª bola",
            focus_short="tu 3.ª bola",
            prescription="3 series × 10 secuencias",
            target_label="Objetivo: ≥ 8/10 terceras bolas dentro con giro",
            target_hits=8,
            target_total=10,
            how_to=[
                "Saca corto, recupera pies rápido y abre la 3.ª bola con más giro que fuerza.",
                "Apunta a una zona amplia del revés o centro rival antes de acelerar en 5.ª bola.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.50, 0.26],
                bounce_1=[0.66, 0.84],
                bounce_2=[0.26, 0.16],
                target_zone=[0.10, 0.05, 0.48, 0.30],
                spin="top",
                note="Rotación antes que fuerza",
            ),
        ),
        "third_forehand_errors": dict(
            title="3.ª bola de derecha con giro",
            focus_short="la 3.ª bola de derecha",
            prescription="3 series × 10 secuencias",
            target_label="Objetivo: ≥ 8/10 aperturas de derecha dentro",
            target_hits=8,
            target_total=10,
            how_to=[
                "Saca corto y pivota pronto para golpear la 3.ª bola delante del cuerpo.",
                "Prioriza un primer topspin con arco alto sobre bola cortada.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.54, 0.26],
                bounce_1=[0.74, 0.86],
                bounce_2=[0.24, 0.14],
                target_zone=[0.08, 0.04, 0.46, 0.28],
                spin="top",
                note="Topspin con arco",
            ),
        ),
        "third_backhand_errors": dict(
            title="3.ª bola de revés con control",
            focus_short="la 3.ª bola de revés",
            prescription="3 series × 10 secuencias",
            target_label="Objetivo: ≥ 8/10 aperturas de revés dentro",
            target_hits=8,
            target_total=10,
            how_to=[
                "Mantén el codo delante y acelera muñeca hacia arriba para levantar el cortado.",
                "Dirige el revés cruzado al fondo antes de cambiar a paralelo.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.44, 0.26],
                bounce_1=[0.24, 0.84],
                bounce_2=[0.24, 0.15],
                target_zone=[0.08, 0.04, 0.44, 0.28],
                spin="top",
                note="Revés cruzado con giro",
            ),
        ),
        "long_rallies": dict(
            title="Consistencia en peloteo largo",
            focus_short="los peloteos largos",
            prescription="3 series × 10 peloteos",
            target_label="Objetivo: ≥ 7/10 series de 6+ golpes sin fallo",
            target_hits=7,
            target_total=10,
            how_to=[
                "Mantén el peloteo activo cruzado con margen y recupera siempre al centro.",
                "Espera a que la bola quede corta o alta para cambiar de dirección y cerrar.",
            ],
            diagram=dict(
                mode="rally",
                from_pt=[0.30, 0.16],
                bounce_1=[0.34, 0.82],
                bounce_2=[0.68, 0.16],
                target_zone=[0.46, 0.06, 0.86, 0.30],
                spin="top",
                note="Regularidad + cambio",
            ),
        ),
        "stroke_forehand": dict(
            title="Regularidad de derecha en movimiento",
            focus_short="los fallos de derecha",
            prescription="3 series × 12 bolas",
            target_label="Objetivo: ≥ 10/12 derechas limpias en mesa",
            target_hits=10,
            target_total=12,
            how_to=[
                "Alterna 1 derecha desde el centro y 1 desde el lado de derecha (Falkenberg).",
                "Acompaña hacia delante con piernas antes de acelerar el antebrazo.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.36, 0.16],
                bounce_1=[0.74, 0.84],
                bounce_2=[0.30, 0.16],
                target_zone=[0.12, 0.06, 0.54, 0.30],
                spin="top",
                note="Derecha equilibrada",
            ),
        ),
        "stroke_backhand": dict(
            title="Revés compacto y bloque activo",
            focus_short="los fallos de revés",
            prescription="3 series × 12 bolas",
            target_label="Objetivo: ≥ 10/12 reveses consistentes",
            target_hits=10,
            target_total=12,
            how_to=[
                "Acorta la preparación del revés y golpea siempre delante del pecho.",
                "Dirige primero al fondo cruzado con buena altura sobre la red.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.28, 0.16],
                bounce_1=[0.24, 0.82],
                bounce_2=[0.26, 0.16],
                target_zone=[0.10, 0.06, 0.48, 0.30],
                spin="top",
                note="Gesto compacto",
            ),
        ),
        "net_misses": dict(
            title="Levantar bola cortada con margen",
            focus_short="los fallos a la red",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 bolas limpias sobre la red",
            target_hits=8,
            target_total=10,
            how_to=[
                "Flexiona un poco más las rodillas y cepilla de abajo arriba ante efecto cortado.",
                "Busca pasar la red con un palmo de margen antes de buscar velocidad.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.50, 0.18],
                bounce_1=[0.56, 0.80],
                bounce_2=[0.46, 0.18],
                target_zone=[0.26, 0.06, 0.72, 0.30],
                spin="top",
                note="Más arco sobre la red",
            ),
        ),
        "out_misses": dict(
            title="Control de trayectoria (evitar bolas fuera)",
            focus_short="los fallos fuera de mesa",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 ataques que caigan en el último tercio",
            target_hits=8,
            target_total=10,
            how_to=[
                "Cierra ligeramente la pala y acelera hacia delante-arriba para generar parábola.",
                "Contacta en el punto alto del bote para que la bola baje antes del fondo.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.50, 0.18],
                bounce_1=[0.60, 0.82],
                bounce_2=[0.50, 0.22],
                target_zone=[0.24, 0.10, 0.76, 0.34],
                spin="top",
                note="Cierra pala y cepilla",
            ),
        ),
        "spin_back_open": dict(
            title="Apertura de primera bola ante cortada",
            focus_short="abrir ante bola cortada",
            prescription="3 series × 10 bolas cortadas",
            target_label="Objetivo: ≥ 8/10 aperturas con giro en lugar de cortar de nuevo",
            target_hits=8,
            target_total=10,
            how_to=[
                "Pide bolas cortadas largas y comprométete a levantarlas en vez de cortar.",
                "Prioriza cepillar de abajo arriba con buena parábola antes que buscar potencia.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.30, 0.12],
                bounce_1=[0.34, 0.84],
                bounce_2=[0.26, 0.16],
                target_zone=[0.10, 0.05, 0.50, 0.28],
                spin="back",
                note="Levantar y tomar iniciativa",
            ),
        ),
        "spin_back_lift_win": dict(
            title="Apertura segura ante cortada + continuación",
            focus_short="tu apertura ante bola cortada",
            prescription="3 series × 10 secuencias",
            target_label="Objetivo: ≥ 7/10 aperturas con giro listas para el siguiente golpe",
            target_hits=7,
            target_total=10,
            how_to=[
                "Levanta la cortada con mucho giro al codo o revés rival sin apurar líneas.",
                "Recupera posición al instante tras cepillar para rematar el bloqueo rival.",
            ],
            diagram=dict(
                mode="attack",
                from_pt=[0.52, 0.12],
                bounce_1=[0.62, 0.82],
                bounce_2=[0.46, 0.16],
                target_zone=[0.28, 0.06, 0.66, 0.28],
                spin="back",
                note="Giro al codo + recuperar",
            ),
        ),
        "spin_back_control": dict(
            title="Control y ajuste ante bola cortada",
            focus_short="el control ante cortada",
            prescription="3 series × 12 bolas cortadas",
            target_label="Objetivo: ≥ 10/12 devoluciones bajas o aperturas dentro",
            target_hits=10,
            target_total=12,
            how_to=[
                "Lee el efecto pronto: cepilla hacia arriba si abres, o abre pala si cortas bajo.",
                "Evita dejarla en la red o levantarla demasiado alta al centro.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.48, 0.10],
                bounce_1=[0.44, 0.78],
                bounce_2=[0.30, 0.20],
                target_zone=[0.14, 0.08, 0.56, 0.34],
                spin="back",
                note="Leer efecto y pasar bajo",
            ),
        ),
        "spin_top_control": dict(
            title="Bloqueo activo y control ante liftada",
            focus_short="controlar la bola liftada",
            prescription="3 series × 12 bolas liftadas",
            target_label="Objetivo: ≥ 10/12 bloqueos firmes profundos a la mesa",
            target_hits=10,
            target_total=12,
            how_to=[
                "Contacta pronto tras el bote con la pala ligeramente cerrada y antebrazo firme.",
                "Amortigua el efecto con mano relajada y dirige al codo o esquina abierta.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.26, 0.12],
                bounce_1=[0.32, 0.80],
                bounce_2=[0.74, 0.18],
                target_zone=[0.54, 0.06, 0.90, 0.30],
                spin="top",
                note="Pala cerrada tras el bote",
            ),
        ),
    }

    if pattern_id == "ball_zone":
        row = (meta or {}).get("row", "long")
        col = (meta or {}).get("col", "center")
        col_x = {"left": 0.20, "center": 0.50, "right": 0.80}.get(col, 0.50)
        row_y = {"short": 0.62, "mid": 0.76, "long": 0.90}.get(row, 0.88)
        if es:
            r_lbl = {"short": "corta", "mid": "media", "long": "larga"}.get(row, "larga")
            c_lbl = {"left": "a la izquierda", "center": "al centro", "right": "a la derecha"}.get(
                col, "al centro"
            )
            return dict(
                title=f"Multibola: bola {r_lbl} {c_lbl}",
                focus_short=f"la bola {r_lbl} {c_lbl}",
                prescription="3 series × 10 bolas",
                target_label="Objetivo: ≥ 8/10 devoluciones sólidas",
                target_hits=8,
                target_total=10,
                how_to=[
                    f"Entrena bolas repetidas hacia tu zona {r_lbl} {c_lbl} variando ritmo.",
                    "Ajusta los pies antes de golpear y devuelve profundo al centro o esquina.",
                ],
                diagram=dict(
                    mode="receive",
                    from_pt=[0.50, 0.08],
                    bounce_1=[col_x, row_y],
                    bounce_2=[1.0 - col_x * 0.5 - 0.25, 0.18],
                    target_zone=[0.25, 0.06, 0.75, 0.30],
                    spin="neutral",
                    note=f"Bola {r_lbl} {c_lbl}",
                ),
            )
        r_en = {"short": "short", "mid": "mid-depth", "long": "deep"}.get(row, "deep")
        c_en = {"left": "to the left", "center": "to the middle", "right": "to the right"}.get(
            col, "to the middle"
        )
        return dict(
            title=f"Multiball: {r_en} ball {c_en}",
            focus_short=f"{r_en} balls {c_en}",
            prescription="3 sets × 10 balls",
            target_label="Target: ≥ 8/10 solid returns",
            target_hits=8,
            target_total=10,
            how_to=[
                f"Have a partner feed repeated {r_en} balls {c_en} with varied pace.",
                "Set your feet before swinging and return deep to middle or corner.",
            ],
            diagram=dict(
                mode="receive",
                from_pt=[0.50, 0.08],
                bounce_1=[col_x, row_y],
                bounce_2=[1.0 - col_x * 0.5 - 0.25, 0.18],
                target_zone=[0.25, 0.06, 0.75, 0.30],
                spin="neutral",
                note=f"{r_en.title()} {c_en}",
            ),
        )

    base = specs.get(
        pattern_id,
        dict(
            title="Control y regularidad táctica",
            focus_short="tu patrón clave",
            prescription="3 series × 10 bolas",
            target_label="Objetivo: ≥ 8/10 bolas en zona",
            target_hits=8,
            target_total=10,
            how_to=[
                "Repite la situación clave en series cortas de 10 bolas midiendo aciertos.",
                "Prioriza colocación y margen antes de subir velocidad.",
            ],
            diagram=dict(
                mode="rally",
                from_pt=[0.50, 0.14],
                bounce_1=[0.50, 0.78],
                bounce_2=[0.50, 0.18],
                target_zone=[0.26, 0.08, 0.74, 0.32],
                spin="neutral",
                note="Zona objetivo",
            ),
        ),
    )
    if es:
        return base
    en = _EN_COPY.get(pattern_id)
    if not en:
        return base
    return dict(
        base,
        title=en["title"],
        focus_short=en["focus_short"],
        prescription=en["prescription"],
        target_label=en["target_label"],
        how_to=en["how_to"],
        diagram=dict(base["diagram"], note=en["note"]),
    )


def load_plan_file(path: Path) -> dict:
    if not path.is_file():
        return dict(version=PLAN_VERSION, week=_iso_week(), drills=[], dismissed=[])
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Invalid training plan root")
        raw_drills = raw.get("drills") or []
        valid_drills = [
            d for d in raw_drills if isinstance(d, dict) and d.get("id") and d.get("pattern_id")
        ]
        return dict(
            version=PLAN_VERSION,
            week=str(raw.get("week") or _iso_week()),
            drills=valid_drills,
            dismissed=[str(x) for x in (raw.get("dismissed") or []) if isinstance(x, str)],
        )
    except (OSError, ValueError, TypeError):
        logger.warning("Corrupt training plan at %s; backing up to .bak", path, exc_info=True)
        with contextlib.suppress(OSError):
            path.replace(path.with_suffix(".json.bak"))
        return dict(version=PLAN_VERSION, week=_iso_week(), drills=[], dismissed=[])


def save_plan_file(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _rank_recurring_patterns(
    eligible: list[tuple[str, str, dict]],
    dismissed: set[str],
) -> list[dict]:
    """Rank recurring weaknesses across the player's non-Pro matches."""
    buckets: dict[str, dict] = {}
    recent = eligible[-6:]  # weight last 6 matches most strongly
    for _m_id, _, rep in recent:
        for item in rep.get("focus") or ():
            pid = str(item.get("id") or "")
            meta = item.get("meta") or {}
            key = drill_key(pid, meta)
            if not pid or key in dismissed:
                continue
            b = buckets.setdefault(
                key,
                dict(
                    key=key,
                    pattern_id=pid,
                    meta=meta,
                    score=0.0,
                    losses=0,
                    matches=0,
                ),
            )
            exc = float(item.get("excess") or 1.5)
            b["score"] += exc + 1.2
            b["losses"] += int(item.get("losses") or 0)
            b["matches"] += 1

    ranked = sorted(
        buckets.values(),
        key=lambda x: (x["matches"], x["score"], x["losses"]),
        reverse=True,
    )
    return ranked


def _collect_examples(
    eligible: list[tuple[str, str, dict]],
    pattern_id: str,
    meta: dict | None,
    limit: int = 4,
) -> list[dict]:
    """Collect up to ``limit`` real error clip references from recent matches."""
    out: list[dict] = []
    for m_id, m_name, rep in reversed(eligible):
        _, _, err_ids = extract_pattern_metric(rep, pattern_id, meta)
        rallies = rep.get("rallies") or []
        for r_idx in reversed(err_ids):
            if 0 <= r_idx < len(rallies):
                r = rallies[r_idx]
                if r.get("serve") is None or r.get("start") is None or r.get("end") is None:
                    continue
                out.append(
                    dict(
                        match_id=m_id,
                        match_name=m_name,
                        rally=r_idx,
                        serve=r["serve"],
                        start=r["start"],
                        end=r["end"],
                    )
                )
                if len(out) >= limit:
                    return out
    return out


def _baseline_stats(
    eligible: list[tuple[str, str, dict]],
    pattern_id: str,
    meta: dict | None,
) -> tuple[list[str], int, int]:
    ids: list[str] = []
    ok_sum, n_sum = 0, 0
    for m_id, _, rep in eligible:
        ok, n, _ = extract_pattern_metric(rep, pattern_id, meta)
        ids.append(m_id)
        ok_sum += ok
        n_sum += n
    return ids, ok_sum, n_sum


def _hydrate_drill(
    entry: dict,
    eligible: list[tuple[str, str, dict]],
    *,
    lang: str = "es",
) -> dict:
    pid = str(entry["pattern_id"])
    meta = entry.get("meta") or {}
    spec = drill_spec(pid, meta, lang=lang)
    base_ids = set(entry.get("baseline_match_ids") or [])
    base_ok = int(entry.get("baseline_ok") or 0)
    base_n = int(entry.get("baseline_n") or 0)

    # Evaluate matches added after baseline_match_ids (ordered chronologically by creation).
    after_ok = 0
    after_n = 0
    after_matches = 0
    for m_id, _, rep in eligible:
        if m_id in base_ids:
            continue
        ok, n, _ = extract_pattern_metric(rep, pid, meta)
        if n > 0:
            after_matches += 1
            after_ok += ok
            after_n += n

    prog = bayesian_progress(base_ok, base_n, after_ok, after_n, after_matches)
    sessions = list(entry.get("sessions") or [])
    examples = _collect_examples(eligible, pid, meta, limit=4)

    return dict(
        id=str(entry["id"]),
        pattern_id=pid,
        meta=meta,
        pinned=bool(entry.get("pinned")),
        created_at=entry.get("created_at"),
        title=spec["title"],
        focus_short=spec["focus_short"],
        prescription=spec["prescription"],
        target_label=spec["target_label"],
        target_hits=spec["target_hits"],
        target_total=spec["target_total"],
        how_to=spec["how_to"],
        diagram=spec["diagram"],
        sessions=sessions,
        progress=prog,
        examples=examples,
    )


def build_plan_view(
    plan_path: Path,
    matches_with_reports: list[tuple[str, str, dict]],
    *,
    refresh: bool = False,
    lang: str = "es",
) -> dict:
    """Load, auto-populate if needed, persist, and return the full weekly Coach plan."""
    es = not str(lang).lower().startswith("en")
    eligible = [m for m in matches_with_reports if not _is_pro_match(m[1])]
    stored = load_plan_file(plan_path)
    changed = False
    cur_week = _iso_week()
    if stored.get("week") != cur_week:
        stored["week"] = cur_week
        changed = True

    if refresh:
        # Keep manually pinned drills and session logs; regenerate auto-suggested slots
        stored["drills"] = [d for d in stored["drills"] if d.get("pinned")]
        stored["dismissed"] = []
        changed = True

    dismissed = set(stored.get("dismissed") or [])
    existing_ids = {str(d["id"]) for d in stored["drills"]}

    if len(stored["drills"]) < MAX_ACTIVE_DRILLS and eligible:
        for cand in _rank_recurring_patterns(eligible, dismissed):
            if len(stored["drills"]) >= MAX_ACTIVE_DRILLS:
                break
            if cand["key"] in existing_ids:
                continue
            b_ids, b_ok, b_n = _baseline_stats(eligible, cand["pattern_id"], cand["meta"])
            stored["drills"].append(
                dict(
                    id=cand["key"],
                    pattern_id=cand["pattern_id"],
                    meta=cand["meta"],
                    pinned=False,
                    created_at=_utc_now(),
                    baseline_match_ids=b_ids,
                    baseline_ok=b_ok,
                    baseline_n=b_n,
                    sessions=[],
                )
            )
            existing_ids.add(cand["key"])
            changed = True

    if changed:
        save_plan_file(plan_path, stored)

    drills = [_hydrate_drill(d, eligible, lang=lang) for d in stored["drills"]]
    total_sessions = sum(len(d["sessions"]) for d in drills)
    done_drills = sum(
        1 for d in drills if d["progress"]["status"] == "improved" or len(d["sessions"]) > 0
    )

    if drills:
        top = drills[0]
        b_loss = max(0, top["progress"]["before_n"] - top["progress"]["before_ok"])
        b_n_top = top["progress"]["before_n"]
        if es:
            headline = (
                f"Esta semana: trabaja {top['focus_short']}. "
                f"Te costó {b_loss} de {b_n_top} acciones en tus últimos partidos."
                if b_n_top > 0
                else f"Esta semana: trabaja {top['focus_short']}."
            )
        else:
            headline = (
                f"This week: focus on {top['focus_short']}. "
                f"It cost you {b_loss} of {b_n_top} chances in recent matches."
                if b_n_top > 0
                else f"This week: focus on {top['focus_short']}."
            )
    elif not eligible:
        headline = (
            "Analiza al menos un partido con marcador para generar tu plan semanal."
            if es
            else "Analyze at least one scored match to generate your weekly plan."
        )
    else:
        headline = (
            "Sin patrones claros de error todavía: sigue jugando y registrando partidos."
            if es
            else "No clear error pattern yet — keep playing and logging matches."
        )

    return dict(
        week=stored["week"],
        match_count=len(eligible),
        headline=headline,
        total_sessions=total_sessions,
        completed_count=done_drills,
        drills=drills,
    )


def pin_drill(
    plan_path: Path,
    matches_with_reports: list[tuple[str, str, dict]],
    pattern_id: str,
    meta: dict | None = None,
    *,
    lang: str = "es",
) -> dict:
    """Pin a priority from a match report into the user's weekly training plan."""
    eligible = [m for m in matches_with_reports if not _is_pro_match(m[1])]
    stored = load_plan_file(plan_path)
    key = drill_key(pattern_id, meta)
    stored["dismissed"] = [d for d in stored.get("dismissed") or [] if d != key]

    for d in stored["drills"]:
        if d["id"] == key:
            d["pinned"] = True
            save_plan_file(plan_path, stored)
            return build_plan_view(plan_path, matches_with_reports, lang=lang)

    # Make room only by replacing an unpinned suggestion; never silently erase a pinned drill.
    if len(stored["drills"]) >= MAX_ACTIVE_DRILLS:
        unpinned = [
            i
            for i in range(len(stored["drills"]) - 1, -1, -1)
            if not stored["drills"][i].get("pinned")
        ]
        if not unpinned:
            msg = (
                "You already have 3 pinned drills; remove one before adding another."
                if str(lang).lower().startswith("en")
                else "Ya tienes 3 ejercicios fijados; quita uno antes de añadir otro."
            )
            raise PlanFullError(msg)
        stored["drills"].pop(unpinned[0])

    norm_meta = (
        dict(
            row=str((meta or {}).get("row") or "long"), col=str((meta or {}).get("col") or "center")
        )
        if pattern_id == "ball_zone"
        else (meta or {})
    )
    b_ids, b_ok, b_n = _baseline_stats(eligible, pattern_id, norm_meta)
    stored["drills"].insert(
        0,
        dict(
            id=key,
            pattern_id=pattern_id,
            meta=norm_meta,
            pinned=True,
            created_at=_utc_now(),
            baseline_match_ids=b_ids,
            baseline_ok=b_ok,
            baseline_n=b_n,
            sessions=[],
        ),
    )
    save_plan_file(plan_path, stored)
    return build_plan_view(plan_path, matches_with_reports, lang=lang)


def dismiss_drill(
    plan_path: Path,
    matches_with_reports: list[tuple[str, str, dict]],
    drill_id: str,
    *,
    lang: str = "es",
) -> dict:
    stored = load_plan_file(plan_path)
    before_len = len(stored["drills"])
    stored["drills"] = [d for d in stored["drills"] if d["id"] != drill_id]
    if len(stored["drills"]) == before_len:
        raise DrillNotFoundError("Ejercicio no encontrado en tu plan")
    if drill_id not in stored["dismissed"]:
        stored["dismissed"].append(drill_id)
    save_plan_file(plan_path, stored)
    return build_plan_view(plan_path, matches_with_reports, lang=lang)


def log_session(
    plan_path: Path,
    matches_with_reports: list[tuple[str, str, dict]],
    drill_id: str,
    hits: int,
    total: int,
    *,
    lang: str = "es",
) -> dict:
    stored = load_plan_file(plan_path)
    found = next((d for d in stored["drills"] if d["id"] == drill_id), None)
    if found is None:
        raise DrillNotFoundError("Ejercicio no encontrado en tu plan")
    entry = dict(
        id=uuid.uuid4().hex[:8],
        date=datetime.now(UTC).strftime("%Y-%m-%d"),
        hits=max(0, min(hits, total)),
        total=max(1, total),
    )
    found.setdefault("sessions", []).append(entry)
    save_plan_file(plan_path, stored)
    return build_plan_view(plan_path, matches_with_reports, lang=lang)
