"""Opening-phase tactical breakdown (serve, receive, 3rd ball) and prioritized match focus.

Pure deterministic analysis over the already-built ``rallies`` and ``shots`` of a
``MatchReport`` — zero video decoding, zero GPU work, zero re-analysis.
"""

from __future__ import annotations

from collections import defaultdict

from .calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM

NET_CM = TABLE_LENGTH_CM / 2.0
# Same boundary as row 2 ("larga") in report.square(): < 91.3 cm is short/half-long, >= is long.
SHORT_MAX_CM = 2.0 * NET_CM / 3.0
BAYES_K = 6.0
MIN_N = 6
MIN_LOSSES = 4
MIN_EXCESS = 1.6
MIN_STRENGTH_EXCESS = 1.5
SPIN_MIN_COVERAGE = 0.70
DEDUP_OVERLAP = 0.55

COLS = ("left", "center", "right")
ROWS = ("short", "mid", "long")


def _depth(land: list[float] | tuple[float, float] | None) -> str | None:
    if not land or len(land) < 2:
        return None
    return "short" if float(land[1]) < SHORT_MAX_CM else "long"


def _col(x: float) -> str:
    idx = min(2, max(0, int(x / (TABLE_WIDTH_CM / 3.0))))
    return COLS[idx]


def _cell(land: list[float] | tuple[float, float], mirror_x: bool = False) -> tuple[str, str]:
    x = TABLE_WIDTH_CM - float(land[0]) if mirror_x else float(land[0])
    y = float(land[1])
    c = min(2, max(0, int(x / (TABLE_WIDTH_CM / 3.0))))
    r = min(2, max(0, int(y / (NET_CM / 3.0))))
    return COLS[c], ROWS[r]


def _unique(indices: list[int]) -> list[int]:
    return list(dict.fromkeys(indices))


def _bucket() -> dict:
    return dict(n=0, won=0, errors=0, won_rallies=[], lost_rallies=[], error_rallies=[])


def _record(bucket: dict, rally_idx: int, winner: str, is_error: bool = False) -> None:
    bucket["n"] += 1
    if winner == "me":
        bucket["won"] += 1
        bucket["won_rallies"].append(rally_idx)
    else:
        bucket["lost_rallies"].append(rally_idx)
    if is_error:
        bucket["errors"] += 1
        bucket["error_rallies"].append(rally_idx)


def _pack_bucket(bucket: dict, include_errors: bool = False) -> dict:
    out = dict(
        n=bucket["n"],
        won=bucket["won"],
        won_rallies=_unique(bucket["won_rallies"]),
        lost_rallies=_unique(bucket["lost_rallies"]),
    )
    if include_errors:
        out["errors"] = bucket["errors"]
        out["error_rallies"] = _unique(bucket["error_rallies"])
    return out


def _excess(losses: int, n: int, baseline: float) -> float:
    """Bayesian-smoothed excess losses above baseline: max(0, L - n*p) * n / (n + k)."""
    if n <= 0:
        return 0.0
    base = min(0.75, max(0.10, baseline))
    return max(0.0, (losses - n * base) * n / (n + BAYES_K))


def _other_rate(
    total_n: int, total_losses: int, n: int, losses: int, fallback: float
) -> float:
    other_n = total_n - n
    if other_n >= MIN_N:
        return (total_losses - losses) / other_n
    return fallback


def opening_of(rallies: list[dict], shots: list[dict] | None) -> dict:
    """Structured serve / receive / 3rd-ball breakdown with clickable rally indices."""
    by_rally: dict[int, list[dict]] = defaultdict(list)
    for s in shots or ():
        by_rally[s["rally"]].append(s)

    srv_all = _bucket()
    srv_direct: list[int] = []
    srv_faults: list[int] = []
    srv_depth = {k: _bucket() for k in ("short", "long")}
    srv_col = {k: _bucket() for k in COLS}
    srv_spin = {k: _bucket() for k in ("back", "top")}
    srv_shot_total = 0
    srv_spin_known = 0

    rec_all = _bucket()
    rec_direct_err: list[int] = []
    rec_vs_depth = {k: _bucket() for k in ("short", "long")}
    rec_vs_spin = {k: _bucket() for k in ("back", "top")}
    rec_ret_depth = {k: _bucket() for k in ("short", "long")}
    rec_shot_total = 0
    rec_spin_known = 0

    third_all = _bucket()
    third_kind = {k: _bucket() for k in ("forehand", "backhand")}
    third_spin = {k: _bucket() for k in ("top", "back")}
    third_came = {k: _bucket() for k in ("short", "long")}
    third_spin_known = 0

    for i, r in enumerate(rallies):
        winner = r.get("winner")
        if winner not in ("me", "rival"):
            continue
        seq = by_rally.get(i, [])
        s0 = seq[0] if seq and seq[0].get("kind") == "serve" else None
        s1 = seq[1] if s0 and len(seq) > 1 and seq[1]["mine"] != s0["mine"] else None
        s2 = seq[2] if s1 and len(seq) > 2 and seq[2]["mine"] == s0["mine"] else None

        serving = r.get("serving")
        if serving is None and s0 is not None:
            serving = bool(s0["mine"])

        if serving is True:
            _record(srv_all, i, winner)
            if s0 is not None and s0["mine"]:
                srv_shot_total += 1
                if s0.get("ends") in ("net", "out"):
                    srv_faults.append(i)
                elif (
                    s0.get("ends") == "in"
                    and winner == "me"
                    and (s1 is None or s1.get("ends") in ("net", "out"))
                ):
                    srv_direct.append(i)
                d0 = _depth(s0.get("land"))
                if d0:
                    _record(srv_depth[d0], i, winner)
                if s0.get("land") and not s0.get("guess"):
                    _record(srv_col[_col(float(s0["land"][0]))], i, winner)
                sp0 = s0.get("spin")
                if sp0 in srv_spin:
                    srv_spin_known += 1
                    _record(srv_spin[sp0], i, winner)

                # 3rd ball: rival returned serve cleanly and user hit the 3rd shot.
                if (
                    s1 is not None
                    and s1.get("ends") == "in"
                    and s2 is not None
                    and s2["mine"]
                    and s2.get("ends") in ("in", "net", "out")
                ):
                    err3 = s2["ends"] in ("net", "out")
                    _record(third_all, i, winner, is_error=err3)
                    k2 = s2.get("kind")
                    if k2 in third_kind:
                        _record(third_kind[k2], i, winner, is_error=err3)
                    sp2 = s2.get("spin")
                    if sp2 in third_spin:
                        third_spin_known += 1
                        _record(third_spin[sp2], i, winner, is_error=err3)
                    came3 = _depth(s2.get("came") or s1.get("land"))
                    if came3:
                        _record(third_came[came3], i, winner, is_error=err3)
            elif shots is None and winner == "me" and (r.get("strokes") or 0) in (1, 2):
                srv_direct.append(i)

        elif serving is False:
            _record(rec_all, i, winner)
            if s0 is not None and not s0["mine"]:
                rec_shot_total += 1
                err_rec = s0.get("ends") == "in" and (
                    (s1 is None and winner == "rival")
                    or (s1 is not None and s1["mine"] and s1.get("ends") in ("net", "out"))
                )
                if err_rec:
                    rec_direct_err.append(i)
                d0 = _depth(s0.get("land"))
                if d0:
                    _record(rec_vs_depth[d0], i, winner, is_error=err_rec)
                sp0 = s0.get("spin")
                if sp0 in rec_vs_spin:
                    rec_spin_known += 1
                    _record(rec_vs_spin[sp0], i, winner, is_error=err_rec)
                if (
                    s1 is not None
                    and s1["mine"]
                    and s1.get("ends") == "in"
                    and s1.get("land")
                ):
                    d1 = _depth(s1["land"])
                    if d1:
                        _record(rec_ret_depth[d1], i, winner)

    serve_out = dict(
        **_pack_bucket(srv_all),
        direct_won=dict(n=len(_unique(srv_direct)), rallies=_unique(srv_direct)),
        faults=dict(n=len(_unique(srv_faults)), rallies=_unique(srv_faults)),
        by_depth={k: _pack_bucket(v) for k, v in srv_depth.items()},
        by_col={k: _pack_bucket(v) for k, v in srv_col.items()},
        by_spin={k: _pack_bucket(v) for k, v in srv_spin.items()},
        spin_coverage=round(srv_spin_known / srv_shot_total, 2) if srv_shot_total else 0.0,
    )
    receive_out = dict(
        **_pack_bucket(rec_all),
        direct_errors=dict(n=len(_unique(rec_direct_err)), rallies=_unique(rec_direct_err)),
        vs_depth={k: _pack_bucket(v, include_errors=True) for k, v in rec_vs_depth.items()},
        vs_spin={k: _pack_bucket(v, include_errors=True) for k, v in rec_vs_spin.items()},
        return_depth={k: _pack_bucket(v) for k, v in rec_ret_depth.items()},
        spin_coverage=round(rec_spin_known / rec_shot_total, 2) if rec_shot_total else 0.0,
    )
    third_out = dict(
        **_pack_bucket(third_all, include_errors=True),
        by_kind={k: _pack_bucket(v, include_errors=True) for k, v in third_kind.items()},
        by_spin={k: _pack_bucket(v, include_errors=True) for k, v in third_spin.items()},
        by_came={k: _pack_bucket(v, include_errors=True) for k, v in third_came.items()},
        spin_coverage=round(third_spin_known / third_all["n"], 2) if third_all["n"] else 0.0,
    )
    return dict(
        has_shots=bool(shots),
        serve=serve_out,
        receive=receive_out,
        third=third_out,
    )


def _dedup_and_pick(candidates: list[dict], limit: int) -> list[dict]:
    ranked = sorted(candidates, key=lambda c: (c["excess"], c["losses"], c["n"]), reverse=True)
    kept: list[dict] = []
    for cand in ranked:
        c_set = set(cand["rallies"])
        if not c_set:
            continue
        if any(
            len(c_set & set(prev["rallies"])) / len(c_set) > DEDUP_OVERLAP for prev in kept
        ):
            continue
        kept.append(cand)
        if len(kept) >= limit:
            break
    return kept


def spin_response_of(rallies: list[dict], shots: list[dict] | None) -> dict | None:
    """How the player answers incoming backspin & topspin balls, plus tactical takeaways.

    For every incoming opponent ball that landed in with a known spin (``"back"`` or ``"top"``),
    classifies the player's immediate response into:
    - ``top``: lifted / topspin / block-counter in
    - ``back``: pushed / chopped back in
    - ``miss``: net, out, or no touch on a terminal opponent winner
    - ``other``: returned in, but outgoing spin was not estimated

    Point win rates are computed on *unique* rallies so a long pushing rally counts once.
    Returns ``None`` when there are fewer than 5 labeled incoming balls.
    """
    if not shots:
        return None

    def _empty_group() -> dict:
        return dict(
            n=0,
            top=dict(n=0, rallies=[], by_kind=dict(forehand=0, backhand=0)),
            back=dict(n=0, rallies=[], by_kind=dict(forehand=0, backhand=0)),
            miss=dict(n=0, rallies=[], net=0, out=0, no_touch=0),
            other=dict(n=0, rallies=[]),
        )

    groups = {"back": _empty_group(), "top": _empty_group()}
    n_shots = len(shots)

    for i, s in enumerate(shots):
        if s.get("mine") or s.get("ends") != "in":
            continue
        inc = s.get("spin")
        if inc not in groups:
            continue
        ri = s.get("rally")
        if not isinstance(ri, int) or ri < 0 or ri >= len(rallies):
            continue
        nxt = shots[i + 1] if i + 1 < n_shots and shots[i + 1].get("rally") == ri else None
        g = groups[inc]

        if nxt is None or not nxt.get("mine"):
            if s.get("last"):
                g["n"] += 1
                g["miss"]["n"] += 1
                g["miss"]["no_touch"] += 1
                g["miss"]["rallies"].append(ri)
            continue

        ends = nxt.get("ends")
        if ends in ("net", "out"):
            g["n"] += 1
            g["miss"]["n"] += 1
            g["miss"][ends] += 1
            g["miss"]["rallies"].append(ri)
        elif ends == "in":
            g["n"] += 1
            out_sp = nxt.get("spin")
            kind = nxt.get("kind")
            if out_sp in ("top", "back"):
                b = g[out_sp]
                b["n"] += 1
                b["rallies"].append(ri)
                if kind in ("forehand", "backhand"):
                    b["by_kind"][kind] += 1
            else:
                g["other"]["n"] += 1
                g["other"]["rallies"].append(ri)

    if groups["back"]["n"] + groups["top"]["n"] < 5:
        return None

    def _rally_score(rally_ids: list[int]) -> tuple[list[int], int, int]:
        uniq = _unique(rally_ids)
        won = sum(1 for r_idx in uniq if rallies[r_idx].get("winner") == "me")
        scored = sum(1 for r_idx in uniq if rallies[r_idx].get("winner") in ("me", "rival"))
        return uniq, won, scored

    def _finalize(g: dict) -> dict:
        out: dict = {"n": g["n"]}
        for key in ("top", "back", "miss", "other"):
            raw = g[key]
            uniq, won, scored = _rally_score(raw["rallies"])
            packed = dict(
                n=raw["n"],
                rallies=uniq,
                rallies_won=won,
                rallies_scored=scored,
            )
            if "by_kind" in raw:
                packed["by_kind"] = dict(raw["by_kind"])
            if key == "miss":
                packed["net"] = raw["net"]
                packed["out"] = raw["out"]
                packed["no_touch"] = raw["no_touch"]
            out[key] = packed

        # Pure-push rallies (no lift in the same rally) for fair win-rate comparison vs lifting.
        top_set = set(out["top"]["rallies"])
        pure_back = [r_idx for r_idx in out["back"]["rallies"] if r_idx not in top_set]
        _, pb_won, pb_scored = _rally_score(pure_back)
        out["pure_back_won"] = pb_won
        out["pure_back_scored"] = pb_scored
        return out

    vs_back = _finalize(groups["back"])
    vs_top = _finalize(groups["top"])

    notes: list[dict] = []
    # 1. Backspin opening vs pushing win-rate comparison (highest tactical signal)
    b_top = vs_back["top"]
    b_back = vs_back["back"]
    b_miss = vs_back["miss"]
    b_classified = b_top["n"] + b_back["n"]

    if b_top["rallies_scored"] >= 5 and vs_back["pure_back_scored"] >= 5:
        top_wr = b_top["rallies_won"] / b_top["rallies_scored"]
        push_wr = vs_back["pure_back_won"] / vs_back["pure_back_scored"]
        if top_wr - push_wr >= 0.08:
            notes.append(
                dict(
                    id="back_lift_wins",
                    lift_won=b_top["rallies_won"],
                    lift_scored=b_top["rallies_scored"],
                    lift_pct=round(100 * top_wr),
                    push_won=vs_back["pure_back_won"],
                    push_scored=vs_back["pure_back_scored"],
                    push_pct=round(100 * push_wr),
                )
            )
        elif push_wr - top_wr >= 0.08:
            notes.append(
                dict(
                    id="back_lift_risky",
                    lift_won=b_top["rallies_won"],
                    lift_scored=b_top["rallies_scored"],
                    lift_pct=round(100 * top_wr),
                    push_won=vs_back["pure_back_won"],
                    push_scored=vs_back["pure_back_scored"],
                    push_pct=round(100 * push_wr),
                )
            )

    # 2. Backspin style: mostly pushing vs aggressive opening
    if vs_back["n"] >= 10 and b_classified >= 8:
        push_share = b_back["n"] / b_classified
        lift_share = b_top["n"] / b_classified
        if push_share >= 0.72:
            notes.append(
                dict(
                    id="back_conservative",
                    push_n=b_back["n"],
                    lift_n=b_top["n"],
                    push_pct=round(100 * push_share),
                    total=vs_back["n"],
                )
            )
        elif lift_share >= 0.45:
            notes.append(
                dict(
                    id="back_aggressive",
                    lift_n=b_top["n"],
                    push_n=b_back["n"],
                    lift_pct=round(100 * lift_share),
                    total=vs_back["n"],
                )
            )

    # 3. Dominant miss direction vs backspin (net = not enough lift, out = blade too open)
    if b_miss["n"] >= 5:
        if b_miss["net"] / b_miss["n"] >= 0.55:
            notes.append(dict(id="back_miss_net", net=b_miss["net"], total=b_miss["n"]))
        elif b_miss["out"] / b_miss["n"] >= 0.55:
            notes.append(dict(id="back_miss_out", out=b_miss["out"], total=b_miss["n"]))

    # 4. Topspin response: solid blocking/countering or high miss rate
    t_top = vs_top["top"]
    t_miss = vs_top["miss"]
    if vs_top["n"] >= 8:
        if t_miss["n"] / vs_top["n"] >= 0.35 and t_miss["n"] >= 5:
            notes.append(
                dict(
                    id="top_miss_high",
                    miss=t_miss["n"],
                    total=vs_top["n"],
                    miss_pct=round(100 * t_miss["n"] / vs_top["n"]),
                )
            )
        elif (
            t_top["rallies_scored"] >= 5
            and t_top["rallies_won"] / t_top["rallies_scored"] >= 0.65
        ):
            notes.append(
                dict(
                    id="top_solid",
                    won=t_top["rallies_won"],
                    scored=t_top["rallies_scored"],
                    pct=round(100 * t_top["rallies_won"] / t_top["rallies_scored"]),
                )
            )

    return dict(vs_back=vs_back, vs_top=vs_top, notes=notes[:3])


def summarize(rallies: list[dict], shots: list[dict] | None) -> dict:
    """Compute opening breakdown + spin response + top 0..3 match focus items + strength."""
    opening = opening_of(rallies, shots)
    spin_resp = spin_response_of(rallies, shots)
    played = [r for r in rallies if r.get("winner") != "none"]
    known = [
        (i, r) for i, r in enumerate(rallies) if r.get("winner") in ("me", "rival")
    ]
    if not played or len(known) < 0.70 * len(played):
        return dict(
            opening=opening,
            spin_response=spin_resp,
            focus=[],
            strength=None,
            focus_status="no_score",
        )
    if len(known) < 10:
        return dict(
            opening=opening,
            spin_response=spin_resp,
            focus=[],
            strength=None,
            focus_status="few_points",
        )

    small_sample = len(known) < 30
    max_items = 1 if small_sample else 3
    total_known = len(known)
    overall_loss = sum(1 for _, r in known if r["winner"] == "rival") / total_known

    focus_cands: list[dict] = []
    strength_cands: list[dict] = []

    def add_focus(
        fid: str,
        area: str,
        n: int,
        losses: int,
        won: int,
        baseline: float,
        rally_ids: list[int],
        *,
        min_n: int = MIN_N,
        min_losses: int = MIN_LOSSES,
        min_excess: float = MIN_EXCESS,
        meta: dict | None = None,
    ) -> None:
        ids = _unique(rally_ids)
        if n < min_n or losses < min_losses or not ids:
            return
        exc = _excess(losses, n, baseline)
        if exc < min_excess:
            return
        item = dict(
            id=fid,
            area=area,
            n=n,
            losses=losses,
            won=won,
            excess=round(exc, 2),
            confidence="high" if n >= 12 and not small_sample else "hint",
            rallies=ids,
        )
        if meta:
            item["meta"] = meta
        focus_cands.append(item)

    def add_strength(
        sid: str,
        area: str,
        n: int,
        won: int,
        baseline_win: float,
        rally_ids: list[int],
        *,
        min_n: int = MIN_N,
        meta: dict | None = None,
    ) -> None:
        ids = _unique(rally_ids)
        if n < min_n or not ids:
            return
        exc = _excess(won, n, baseline_win)
        if exc < MIN_STRENGTH_EXCESS:
            return
        item = dict(
            id=sid,
            area=area,
            n=n,
            won=won,
            losses=n - won,
            excess=round(exc, 2),
            confidence="high" if n >= 12 and not small_sample else "hint",
            rallies=ids,
        )
        if meta:
            item["meta"] = meta
        strength_cands.append(item)

    srv = opening["serve"]
    rec = opening["receive"]
    th = opening["third"]

    # --- Serve candidates ---
    srv_n, srv_won = srv["n"], srv["won"]
    srv_losses = srv_n - srv_won
    srv_base = srv_losses / srv_n if srv_n >= MIN_N else 0.45
    add_focus(
        "serve_overall", "serve", srv_n, srv_losses, srv_won, 0.45, srv["lost_rallies"], min_n=8
    )
    add_strength("serve_overall", "serve", srv_n, srv_won, 0.52, srv["won_rallies"], min_n=8)

    if srv["faults"]["n"] >= 3 and srv_n >= MIN_N:
        add_focus(
            "serve_faults",
            "serve",
            srv_n,
            srv["faults"]["n"],
            srv_n - srv["faults"]["n"],
            0.05,
            srv["faults"]["rallies"],
            min_losses=3,
            min_excess=1.4,
        )

    for depth_key in ("short", "long"):
        b = srv["by_depth"][depth_key]
        other = srv["by_depth"]["long" if depth_key == "short" else "short"]
        b_loss = b["n"] - b["won"]
        base_loss = (
            (other["n"] - other["won"]) / other["n"] if other["n"] >= MIN_N else srv_base
        )
        add_focus(
            f"serve_{depth_key}",
            "serve",
            b["n"],
            b_loss,
            b["won"],
            min(0.50, base_loss),
            b["lost_rallies"],
        )
        base_win = other["won"] / other["n"] if other["n"] >= MIN_N else max(0.52, 1.0 - srv_base)
        add_strength(
            f"serve_{depth_key}",
            "serve",
            b["n"],
            b["won"],
            max(0.52, base_win),
            b["won_rallies"],
        )

    # --- Receive candidates ---
    rec_n, rec_won = rec["n"], rec["won"]
    rec_losses = rec_n - rec_won
    rec_base = rec_losses / rec_n if rec_n >= MIN_N else 0.55
    add_focus(
        "receive_overall", "receive", rec_n, rec_losses, rec_won, 0.55, rec["lost_rallies"], min_n=8
    )
    add_strength("receive_overall", "receive", rec_n, rec_won, 0.48, rec["won_rallies"], min_n=8)

    if rec["direct_errors"]["n"] >= MIN_LOSSES and rec_n >= MIN_N:
        add_focus(
            "receive_direct_errors",
            "receive",
            rec_n,
            rec["direct_errors"]["n"],
            rec_n - rec["direct_errors"]["n"],
            0.15,
            rec["direct_errors"]["rallies"],
        )

    for depth_key in ("short", "long"):
        b = rec["vs_depth"][depth_key]
        other = rec["vs_depth"]["long" if depth_key == "short" else "short"]
        add_focus(
            f"receive_err_vs_{depth_key}",
            "receive",
            b["n"],
            b["errors"],
            b["n"] - b["errors"],
            0.15,
            b["error_rallies"],
        )
        b_loss = b["n"] - b["won"]
        base_loss = (
            (other["n"] - other["won"]) / other["n"] if other["n"] >= MIN_N else rec_base
        )
        add_focus(
            f"receive_vs_{depth_key}",
            "receive",
            b["n"],
            b_loss,
            b["won"],
            min(0.55, base_loss),
            b["lost_rallies"],
        )

    if rec["spin_coverage"] >= SPIN_MIN_COVERAGE:
        for spin_key in ("back", "top"):
            b = rec["vs_spin"][spin_key]
            add_focus(
                f"receive_err_vs_{spin_key}",
                "receive",
                b["n"],
                b["errors"],
                b["n"] - b["errors"],
                0.15,
                b["error_rallies"],
            )

    for depth_key in ("long", "short"):
        b = rec["return_depth"][depth_key]
        other = rec["return_depth"]["short" if depth_key == "long" else "long"]
        b_loss = b["n"] - b["won"]
        base_loss = (
            (other["n"] - other["won"]) / other["n"] if other["n"] >= MIN_N else rec_base
        )
        add_focus(
            f"receive_return_{depth_key}",
            "receive",
            b["n"],
            b_loss,
            b["won"],
            min(0.52, base_loss),
            b["lost_rallies"],
        )

    # --- 3rd ball candidates ---
    th_n, th_won, th_err = th["n"], th["won"], th["errors"]
    add_focus(
        "third_errors",
        "third",
        th_n,
        th_err,
        th_n - th_err,
        0.20,
        th["error_rallies"],
    )
    add_strength("third_overall", "third", th_n, th_won, 0.55, th["won_rallies"])
    for kind_key in ("forehand", "backhand"):
        b = th["by_kind"][kind_key]
        add_focus(
            f"third_{kind_key}_errors",
            "third",
            b["n"],
            b["errors"],
            b["n"] - b["errors"],
            0.20,
            b["error_rallies"],
        )
    if th["spin_coverage"] >= SPIN_MIN_COVERAGE:
        top3 = th["by_spin"]["top"]
        add_strength("third_attack", "third", top3["n"], top3["won"], 0.55, top3["won_rallies"])

    # --- Rally & shot-level candidates ---
    long_rallies = [(i, r) for i, r in known if r.get("phase") == "long"]
    if long_rallies:
        lr_won = [i for i, r in long_rallies if r["winner"] == "me"]
        lr_lost = [i for i, r in long_rallies if r["winner"] == "rival"]
        add_focus(
            "long_rallies",
            "rally",
            len(long_rallies),
            len(lr_lost),
            len(lr_won),
            max(0.45, overall_loss),
            lr_lost,
        )
        add_strength(
            "long_rallies",
            "rally",
            len(long_rallies),
            len(lr_won),
            max(0.52, 1.0 - overall_loss),
            lr_won,
        )

    if shots:
        # Opponent rally ball zones (3x3, non-guessed, non-serve bounces so serves stay in receive).
        zone_all: dict[tuple[str, str], int] = defaultdict(int)
        zone_miss: dict[tuple[str, str], list[int]] = defaultdict(list)
        faced_total = faced_missed = 0
        for idx, ball in enumerate(shots):
            if (
                ball["mine"]
                or ball.get("kind") == "serve"
                or not ball.get("land")
                or ball.get("guess")
            ):
                continue
            nxt = shots[idx + 1] if idx + 1 < len(shots) else None
            if not nxt or nxt["rally"] != ball["rally"] or not nxt["mine"]:
                if not (ball.get("last") and ball.get("ends") == "in"):
                    continue
                missed = True
            else:
                missed = nxt.get("ends") in ("net", "out")
            cell_key = _cell(ball["land"], mirror_x=True)
            faced_total += 1
            zone_all[cell_key] += 1
            if missed:
                faced_missed += 1
                zone_miss[cell_key].append(ball["rally"])

        if faced_total >= 10:
            faced_base = faced_missed / faced_total
            for (col, row), cnt in zone_all.items():
                miss_ids = zone_miss[(col, row)]
                base = _other_rate(faced_total, faced_missed, cnt, len(miss_ids), faced_base)
                add_focus(
                    "ball_zone",
                    "rally",
                    cnt,
                    len(miss_ids),
                    cnt - len(miss_ids),
                    min(0.32, base),
                    miss_ids,
                    meta=dict(col=col, row=row),
                )

        my_shots = [s for s in shots if s.get("mine") and s.get("ends") in ("in", "net", "out")]
        net_rallies = [s["rally"] for s in my_shots if s["ends"] == "net"]
        out_rallies = [s["rally"] for s in my_shots if s["ends"] == "out"]
        tot_miss = len(net_rallies) + len(out_rallies)
        if tot_miss >= 8:
            if len(net_rallies) / tot_miss >= 0.65:
                add_focus(
                    "net_misses",
                    "rally",
                    tot_miss,
                    len(net_rallies),
                    len(out_rallies),
                    0.55,
                    net_rallies,
                    min_excess=1.6,
                )
            elif len(out_rallies) / tot_miss >= 0.65:
                add_focus(
                    "out_misses",
                    "rally",
                    tot_miss,
                    len(out_rallies),
                    len(net_rallies),
                    0.55,
                    out_rallies,
                    min_excess=1.6,
                )

        for kind_key in ("forehand", "backhand"):
            ks = [s for s in my_shots if s.get("kind") == kind_key]
            bad = [s["rally"] for s in ks if s["ends"] in ("net", "out")]
            good = [s["rally"] for s in ks if s["ends"] == "in"]
            add_focus(
                f"stroke_{kind_key}",
                "rally",
                len(ks),
                len(bad),
                len(good),
                0.24,
                bad,
                min_n=8,
            )
            add_strength(
                f"stroke_{kind_key}",
                "rally",
                len(ks),
                len(good),
                0.75,
                good,
                min_n=8,
            )

    focus = _dedup_and_pick(focus_cands, max_items)
    focus_ids = {f["id"] for f in focus}
    compatible_strengths = [
        c
        for c in strength_cands
        if c["id"] not in focus_ids and f"{c['area']}_overall" not in focus_ids
    ]
    strength = (
        max(compatible_strengths, key=lambda c: (c["excess"], c["won"], c["n"]))
        if compatible_strengths
        else None
    )
    status = "ok" if focus else "balanced"
    return dict(
        opening=opening,
        spin_response=spin_resp,
        focus=focus,
        strength=strength,
        focus_status=status,
    )
