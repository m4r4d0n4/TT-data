from tt_data.pipeline import insights


def _rally(winner="me", serving=True, strokes=4, phase="early"):
    return dict(
        start=0.0,
        serve=0.5,
        end=4.0,
        set=1,
        winner=winner,
        source="board",
        guess=None,
        serving=serving,
        strokes=strokes,
        last="forehand",
        phase=phase,
    )


def _shot(
    rally,
    mine,
    kind,
    land=None,
    ends="in",
    *,
    guess=False,
    came=None,
    last=False,
    spin=None,
):
    return dict(
        rally=rally,
        time=rally * 10.0 + (0.0 if kind == "serve" else 0.6),
        mine=mine,
        kind=kind,
        land=land,
        guess=guess,
        came=came,
        ends=ends,
        miss=None,
        last=last,
        speed=None,
        spin=spin,
    )


def test_status_gates_no_score_and_few_points():
    rallies = [_rally(winner=None) for _ in range(12)]
    out = insights.summarize(rallies, None)
    assert out["focus_status"] == "no_score"
    assert out["focus"] == []
    assert out["strength"] is None

    few = [_rally(winner="rival") for _ in range(8)]
    out_few = insights.summarize(few, None)
    assert out_few["focus_status"] == "few_points"
    assert out_few["focus"] == []


def test_opening_breakdown_and_focus_ranking_with_dedup():
    rallies = []
    shots = []
    # 12 short serves by me: win 10, lose 2.
    for i in range(12):
        w = "me" if i < 10 else "rival"
        rallies.append(_rally(winner=w, serving=True, strokes=3))
        shots.append(_shot(i, True, "serve", land=[75.0, 50.0], spin="back"))
        shots.append(_shot(i, False, "backhand", land=[75.0, 60.0]))
        shots.append(
            _shot(
                i,
                True,
                "forehand",
                land=[75.0, 110.0] if w == "me" else None,
                ends="in" if w == "me" else "net",
                came=[75.0, 60.0],
                spin="top",
                last=True,
            )
        )

    # 12 long serves by me: win 2, lose 10 (rival attacks to different corners).
    for k in range(12):
        i = 12 + k
        w = "me" if k < 2 else "rival"
        rallies.append(_rally(winner=w, serving=True, strokes=2))
        shots.append(_shot(i, True, "serve", land=[120.0, 115.0], spin="top"))
        x_ret = 25.0 + (k % 3) * 50.0
        shots.append(
            _shot(
                i,
                False,
                "forehand",
                land=[x_ret, 115.0] if w == "rival" else None,
                ends="in" if w == "rival" else "out",
                last=True,
            )
        )

    # 14 rival serves (backspin, long): I miss 9 direct returns into the net!
    for k in range(14):
        i = 24 + k
        missed = k < 9
        w = "rival" if missed else "me"
        rallies.append(_rally(winner=w, serving=False, strokes=2))
        shots.append(_shot(i, False, "serve", land=[120.0, 115.0], spin="back"))
        shots.append(
            _shot(
                i,
                True,
                "backhand",
                land=None if missed else [75.0, 80.0],
                ends="net" if missed else "in",
                last=missed,
            )
        )

    out = insights.summarize(rallies, shots)
    assert out["focus_status"] == "ok"
    op = out["opening"]
    assert op["has_shots"] is True
    assert op["serve"]["n"] == 24 and op["serve"]["won"] == 12
    assert op["serve"]["by_depth"]["short"]["won"] == 10
    assert op["serve"]["by_depth"]["long"]["won"] == 2
    assert op["receive"]["direct_errors"]["n"] == 9
    assert op["receive"]["spin_coverage"] == 1.0
    assert op["third"]["n"] == 12 and op["third"]["errors"] == 2

    ids = [f["id"] for f in out["focus"]]
    assert "serve_long" in ids
    # Receive direct errors + receive_err_vs_long + receive_err_vs_back share the exact same
    # 9 rallies, so deduplication must keep ONLY ONE of them, not all three!
    rec_items = [f for f in out["focus"] if f["area"] == "receive"]
    assert len(rec_items) == 1
    assert out["strength"] is not None
    assert out["strength"]["id"] in ("serve_short", "third_overall", "third_attack")


def test_spin_insights_skipped_when_coverage_below_threshold():
    rallies = []
    shots = []
    # 12 rival serves where 8 are direct return errors, but spin is known on only 6/12 (50% < 70%).
    for i in range(12):
        missed = i < 8
        rallies.append(_rally(winner="rival" if missed else "me", serving=False, strokes=2))
        shots.append(
            _shot(i, False, "serve", land=[75.0, 110.0], spin="back" if i < 6 else None)
        )
        shots.append(
            _shot(
                i,
                True,
                "backhand",
                land=None if missed else [75.0, 80.0],
                ends="net" if missed else "in",
            )
        )
    # Pad to >=30 points with balanced rallies so full rules apply.
    for k in range(20):
        i = 12 + k
        rallies.append(_rally(winner="me" if k % 2 == 0 else "rival", serving=True, strokes=4))
    out = insights.summarize(rallies, shots)
    assert out["opening"]["receive"]["spin_coverage"] == 0.5
    assert all(f["id"] not in ("receive_err_vs_back", "receive_err_vs_top") for f in out["focus"])


def test_guessed_bounces_excluded_from_fine_zone_focus():
    rallies = []
    shots = []
    # 10 missed balls in the same 3x3 zone, ALL marked guess=True -> must NOT trigger ball_zone.
    for i in range(16):
        missed = i < 10
        rallies.append(_rally(winner="rival" if missed else "me", serving=False, strokes=4))
        shots.append(_shot(i, False, "forehand", land=[20.0, 120.0], guess=True))
        shots.append(
            _shot(
                i,
                True,
                "backhand",
                land=None if missed else [75.0, 80.0],
                ends="out" if missed else "in",
            )
        )
    out = insights.summarize(rallies, shots)
    assert all(f["id"] != "ball_zone" for f in out["focus"])


def test_balanced_match_produces_no_forced_focus_and_small_sample_caps_to_one():
    balanced = [
        _rally(winner="me" if i % 2 == 0 else "rival", serving=(i % 4 < 2)) for i in range(40)
    ]
    out = insights.summarize(balanced, None)
    assert out["focus_status"] == "balanced"
    assert out["focus"] == []

    # 20 points (< 30) with two clear leaks -> capped to at most 1 priority with confidence='hint'.
    small = [_rally(winner="rival", serving=(i < 10), phase="long") for i in range(20)]
    out_small = insights.summarize(small, None)
    assert len(out_small["focus"]) <= 1
    if out_small["focus"]:
        assert out_small["focus"][0]["confidence"] == "hint"
