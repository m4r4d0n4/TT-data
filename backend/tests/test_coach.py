"""Unit and HTTP tests for the weekly Coach engine and Bayesian progress tracking."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.models import CalibrationConfig, MatchSegment, Point2D
from tt_data.pipeline import analysis, coach


def _fake_report(serve_long_won: int, serve_long_n: int, focus_id: str = "serve_long") -> dict:
    lost = serve_long_n - serve_long_won
    rallies = [
        dict(
            start=float(i * 4 + 1),
            serve=float(i * 4 + 1.1),
            end=float(i * 4 + 3.0),
            winner="me" if i < serve_long_won else "rival",
            serving=True,
            phase="start",
        )
        for i in range(serve_long_n)
    ]
    lost_ids = [i for i in range(serve_long_won, serve_long_n)]
    won_ids = [i for i in range(serve_long_won)]
    return dict(
        rallies=rallies,
        shots=[],
        opening=dict(
            serve=dict(
                n=serve_long_n,
                won=serve_long_won,
                won_rallies=won_ids,
                lost_rallies=lost_ids,
                faults=dict(n=0, rallies=[]),
                by_depth=dict(
                    long=dict(
                        n=serve_long_n,
                        won=serve_long_won,
                        won_rallies=won_ids,
                        lost_rallies=lost_ids,
                    ),
                    short=dict(n=0, won=0, won_rallies=[], lost_rallies=[]),
                ),
            ),
            receive=dict(n=0, won=0, direct_errors=dict(n=0, rallies=[]), vs_depth={}),
            third=dict(n=0, won=0, errors=0, by_kind={}),
        ),
        focus=[
            dict(
                id=focus_id,
                n=serve_long_n,
                won=serve_long_won,
                losses=lost,
                excess=3.5,
                confidence="high",
                rallies=lost_ids,
            )
        ],
    )


def test_bayesian_progress_respects_sample_gates_and_detects_improvement():
    # Insufficient new matches (< 2) or opportunities (< 15) -> collecting
    c1 = coach.bayesian_progress(6, 20, 14, 16, after_matches=1)
    assert c1["status"] == "collecting" and c1["prob_improved"] is None
    c2 = coach.bayesian_progress(6, 20, 10, 12, after_matches=2)
    assert c2["status"] == "collecting" and c2["prob_improved"] is None

    # Clear improvement across >= 2 matches and >= 15 opportunities -> improved (P >= 0.80)
    imp = coach.bayesian_progress(6, 20, 18, 22, after_matches=2)
    assert imp["status"] == "improved"
    assert imp["prob_improved"] is not None and imp["prob_improved"] >= 0.95
    assert imp["before_ci"] is not None and imp["after_ci"] is not None

    # Borderline trending case: 0.60 <= P < 0.80 -> trending (not improved)
    trend = coach.bayesian_progress(10, 20, 12, 20, after_matches=2)
    assert trend["status"] == "trending"
    assert trend["prob_improved"] is not None and 0.60 <= trend["prob_improved"] < 0.80

    # Flat or worse -> steady
    flat = coach.bayesian_progress(12, 20, 11, 20, after_matches=2)
    assert flat["status"] == "steady"


def test_corrupt_plan_is_backed_up_and_en_lang_works(tmp_path):
    plan_path = tmp_path / "training_plan.json"
    plan_path.write_text("{corrupt json!!!", encoding="utf-8")
    matches = [("m1", "Jornada 5", _fake_report(5, 16, "serve_long"))]
    view = coach.build_plan_view(plan_path, matches, lang="en")
    assert plan_path.with_suffix(".json.bak").is_file()
    assert view["drills"][0]["title"] == "Short serve + surprise long"
    assert "This week:" in view["headline"]


def test_plan_auto_populates_excludes_pro_tracks_sessions_and_before_after(tmp_path):
    plan_path = tmp_path / "training_plan.json"
    matches = [
        ("pro1", "Pro · Ma Long vs Fan", _fake_report(2, 18, "receive_overall")),
        ("m1", "Jornada 5", _fake_report(5, 16, "serve_long")),
        ("m2", "Jornada 6", _fake_report(4, 14, "serve_long")),
    ]
    view = coach.build_plan_view(plan_path, matches)
    assert view["match_count"] == 2  # Pro excluded
    assert len(view["drills"]) == 1
    d0 = view["drills"][0]
    assert d0["id"] == "serve_long"
    assert d0["progress"]["before_ok"] == 9 and d0["progress"]["before_n"] == 30
    assert d0["progress"]["status"] == "collecting"
    assert len(d0["examples"]) > 0
    assert "from_pt" in d0["diagram"] and "target_zone" in d0["diagram"]

    # Log a practice session
    after_log = coach.log_session(plan_path, matches, "serve_long", hits=9, total=10)
    assert after_log["total_sessions"] == 1
    assert after_log["drills"][0]["sessions"][0]["hits"] == 9

    # Add 2 new post-baseline matches where serve_long improved dramatically (19/22)
    matches_later = [
        *matches,
        ("m3", "Jornada 7", _fake_report(9, 11, "serve_long")),
        ("m4", "Jornada 8", _fake_report(10, 11, "serve_long")),
    ]
    prog_view = coach.build_plan_view(plan_path, matches_later)
    prog = prog_view["drills"][0]["progress"]
    assert prog["after_matches"] == 2
    assert prog["after_ok"] == 19 and prog["after_n"] == 22
    assert prog["status"] == "improved"

    # Pin a ball_zone drill and dismiss serve_long
    pinned = coach.pin_drill(
        plan_path, matches_later, "ball_zone", meta=dict(row="long", col="left")
    )
    assert pinned["drills"][0]["id"] == "ball_zone:long:left"
    assert pinned["drills"][0]["pinned"] is True

    after_dismiss = coach.dismiss_drill(plan_path, matches_later, "serve_long")
    assert all(d["id"] != "serve_long" for d in after_dismiss["drills"])


def test_coach_http_endpoints(tmp_path, monkeypatch):
    app = create_app(Settings.from_data_dir(tmp_path))
    store = app.state.store
    cal = CalibrationConfig(
        frame_time_sec=1.0,
        table_corners=[
            Point2D(x=0.3, y=0.4),
            Point2D(x=0.7, y=0.4),
            Point2D(x=0.8, y=0.7),
            Point2D(x=0.2, y=0.7),
        ],
    )
    match = MatchSegment(
        id="m1",
        source_id="s1",
        name="Jornada 7",
        start_sec=0.0,
        end_sec=20.0,
        duration_sec=20.0,
        status="ready",
        calibration=cal,
    )
    store.upsert_match(match)
    mdir = store.match_dir("m1")
    mdir.mkdir(parents=True, exist_ok=True)
    store.match_video_path("m1").write_bytes(b"mp4")
    (mdir / "points.json").write_text(
        json.dumps(dict(left="near", confirmed=True, winners=[])), encoding="utf-8"
    )
    fake_data = dict(
        signature="sig",
        bounces=[],
        poses=[],
        trail=[],
        scores=[],
        warnings=[],
        doubts=[],
        sides=["near"],
        strokes=[],
        rallies=[dict(start=1.0, serve=1.1, end=3.0, hits=2)],
    )
    monkeypatch.setattr(analysis, "load", lambda *a, **kw: fake_data)

    with TestClient(app) as client:
        r0 = client.get("/api/coach/plan")
        assert r0.status_code == 200 and r0.json()["match_count"] == 1

        # Pin a drill from Highlights
        r_pin = client.post(
            "/api/coach/drills/pin",
            json=dict(pattern_id="receive_err_vs_short"),
        )
        assert r_pin.status_code == 200
        assert any(d["id"] == "receive_err_vs_short" for d in r_pin.json()["drills"])

        # Log a practice session
        r_sess = client.post(
            "/api/coach/drills/receive_err_vs_short/session",
            json=dict(hits=8, total=10),
        )
        assert r_sess.status_code == 200 and r_sess.json()["total_sessions"] == 1

        # Validation rejects hits > total
        r_bad = client.post(
            "/api/coach/drills/receive_err_vs_short/session",
            json=dict(hits=12, total=10),
        )
        assert r_bad.status_code == 422

        # Missing drill returns 404 on session AND on DELETE (does not pollute dismissed)
        r_404 = client.post("/api/coach/drills/nonexistent/session", json=dict(hits=5, total=10))
        assert r_404.status_code == 404
        r_del_404 = client.delete("/api/coach/drills/nonexistent")
        assert r_del_404.status_code == 404

        # Unknown pattern_id or invalid ball_zone meta returns 422
        assert (
            client.post("/api/coach/drills/pin", json=dict(pattern_id="bogus_id")).status_code
            == 422
        )
        assert (
            client.post(
                "/api/coach/drills/pin",
                json=dict(pattern_id="ball_zone", meta=dict(row="huge", col="left")),
            ).status_code
            == 422
        )

        # Pinning a 4th drill when 3 are already pinned returns 409 Conflict
        assert (
            client.post("/api/coach/drills/pin", json=dict(pattern_id="serve_long")).status_code
            == 200
        )
        assert (
            client.post("/api/coach/drills/pin", json=dict(pattern_id="third_errors")).status_code
            == 200
        )
        assert (
            client.post("/api/coach/drills/pin", json=dict(pattern_id="long_rallies")).status_code
            == 409
        )

        # Dismiss drill
        r_del = client.delete("/api/coach/drills/receive_err_vs_short")
        assert r_del.status_code == 200
        assert all(d["id"] != "receive_err_vs_short" for d in r_del.json()["drills"])


def test_coach_spin_response_patterns_metric_and_pinning():
    rep = dict(
        rallies=[
            dict(winner="me", start=0.0, end=2.0),
            dict(winner="rival", start=3.0, end=5.0),
            dict(winner="rival", start=6.0, end=8.0),
        ],
        spin_response=dict(
            vs_back=dict(
                n=20,
                top=dict(n=4, rallies=[0, 1], rallies_won=1, rallies_scored=2),
                back=dict(n=12, rallies=[1, 2], rallies_won=0, rallies_scored=2),
                miss=dict(n=4, rallies=[2], net=3, out=1, no_touch=0),
                pure_back_won=0,
                pure_back_scored=1,
            ),
            vs_top=dict(
                n=10,
                top=dict(n=6, rallies=[0], rallies_won=1, rallies_scored=1),
                back=dict(n=1, rallies=[1], rallies_won=0, rallies_scored=1),
                miss=dict(n=3, rallies=[2], net=2, out=1, no_touch=0),
                pure_back_won=0,
                pure_back_scored=1,
            ),
        ),
    )
    ok, tot, clips = coach.extract_pattern_metric(rep, "spin_back_open")
    assert (ok, tot, clips) == (4, 16, [2])
    ok, tot, clips = coach.extract_pattern_metric(rep, "spin_back_lift_win")
    assert (ok, tot, clips) == (1, 2, [1])
    ok, tot, clips = coach.extract_pattern_metric(rep, "spin_back_control")
    assert (ok, tot, clips) == (16, 20, [2])
    ok, tot, clips = coach.extract_pattern_metric(rep, "spin_top_control")
    assert (ok, tot, clips) == (7, 10, [2])

    for pid in ("spin_back_open", "spin_back_lift_win", "spin_back_control", "spin_top_control"):
        spec_es = coach.drill_spec(pid, lang="es")
        spec_en = coach.drill_spec(pid, lang="en")
        assert spec_es["title"] != spec_en["title"]
        assert spec_es["diagram"]["spin"] in ("back", "top")
        # None or partial spin_response degrades cleanly without raising.
        assert coach.extract_pattern_metric(dict(rallies=[], spin_response=None), pid) == (0, 0, [])
        assert coach.extract_pattern_metric(
            dict(rallies=[], spin_response=dict(vs_back=dict(n=0))), pid
        ) == (0, 0, [])
