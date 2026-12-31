"""Unit and HTTP tests for the 2-page PDF match report generator."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.models import CalibrationConfig, MatchSegment, Point2D
from tt_data.pipeline import analysis, pdf_report


def _sample_report() -> dict:
    return dict(
        confirmed=True,
        games=[[11, 8], [9, 11], [11, 6]],
        rallies=[
            dict(
                start=1.0,
                serve=1.1,
                end=3.0,
                set=1,
                winner="me",
                serving=True,
                phase="start",
                strokes=2,
            ),
            dict(
                start=5.0,
                serve=5.1,
                end=9.2,
                set=1,
                winner="rival",
                serving=False,
                phase="long",
                strokes=7,
            ),
            dict(
                start=12.0,
                serve=12.1,
                end=15.0,
                set=2,
                winner="me",
                serving=True,
                phase="early",
                strokes=4,
            ),
        ],
        shots=[
            dict(rally=0, time=1.1, mine=True, kind="serve", ends="in", land=[40.0, 60.0]),
            dict(
                rally=1,
                time=5.5,
                mine=False,
                kind="forehand",
                ends="in",
                land=[110.0, 115.0],
                spin="back",
            ),
            dict(
                rally=1,
                time=6.0,
                mine=True,
                kind="backhand",
                ends="net",
                miss=[75.0, 0.0],
                spin="top",
            ),
            dict(
                rally=2,
                time=13.0,
                mine=True,
                kind="forehand",
                ends="out",
                miss=[140.0, 155.0],
                spin="top",
            ),
        ],
        opening=dict(
            has_shots=True,
            serve=dict(
                n=12,
                won=8,
                by_depth=dict(short=dict(n=7, won=5), long=dict(n=5, won=3)),
            ),
            receive=dict(
                n=10,
                won=4,
                direct_errors=dict(n=3),
                vs_depth=dict(
                    short=dict(n=6, won=2, errors=2),
                    long=dict(n=4, won=2, errors=1),
                ),
            ),
            third=dict(
                n=8,
                won=5,
                errors=2,
                by_kind=dict(
                    forehand=dict(n=5, won=4, errors=1),
                    backhand=dict(n=3, won=1, errors=1),
                ),
            ),
        ),
        focus=[
            dict(
                id="receive_err_vs_short",
                n=10,
                losses=6,
                won=4,
                confidence="high",
                rallies=[1],
            ),
            dict(
                id="ball_zone",
                n=8,
                losses=5,
                won=3,
                confidence="hint",
                meta=dict(row="long", col="left"),
                rallies=[1],
            ),
        ],
        strength=dict(id="serve_short", n=12, won=9, losses=3, confidence="high", rallies=[0]),
        focus_status="ok",
    )


def test_build_match_pdf_produces_valid_2_page_pdf_and_anonymizes(monkeypatch):
    import re

    rep = _sample_report()

    pdf_es = pdf_report.build_match_pdf(
        rep,
        match_name="Jornada 7 · Juan vs Pedro (2026-12-30)",
        player_name="Juan",
        rival_name="Pedro",
        anonymize=False,
        lang="es",
    )
    assert pdf_es.startswith(b"%PDF-")
    assert len(pdf_es) > 20_000
    assert len(re.findall(rb"/Type\s*/Page\b", pdf_es)) == 2
    assert pdf_report.pdf_filename("Jornada 7 (2026-12-30)") == "jornada-7-informe.pdf"

    # Spy on _render_page_1 to confirm anonymized strings are passed before rasterization
    seen_args: dict = {}
    orig_p1 = pdf_report._render_page_1

    def spy_p1(*args, **kwargs):
        seen_args.update(kwargs)
        return orig_p1(*args, **kwargs)

    monkeypatch.setattr(pdf_report, "_render_page_1", spy_p1)
    pdf_anon = pdf_report.build_match_pdf(
        rep,
        match_name="SecretoClub · Juan vs Pedro",
        player_name="Juan",
        rival_name="Pedro",
        anonymize=True,
        lang="en",
    )
    assert pdf_anon.startswith(b"%PDF-")
    assert seen_args["title"] == "Analyzed match"
    assert seen_args["player_name"] == "Player A"
    assert seen_args["rival_name"] == "Player B"
    assert b"SecretoClub" not in pdf_anon
    assert b"Juan" not in pdf_anon
    assert b"Pedro" not in pdf_anon
    assert pdf_report.pdf_filename("SecretoClub", anonymize=True) == "informe-partido.pdf"


def test_build_match_pdf_handles_empty_shots_and_unscored_report():
    minimal = dict(
        confirmed=False,
        games=[],
        rallies=[],
        shots=None,
        focus=[],
        strength=None,
        focus_status="no_score",
    )
    pdf = pdf_report.build_match_pdf(minimal, match_name="Sin datos", lang="es")
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 5_000


def test_export_report_pdf_endpoint(tmp_path, monkeypatch):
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
        id="m_pdf",
        source_id="s1",
        name="Jornada 7 · Tramo 2",
        start_sec=0.0,
        end_sec=10.0,
        duration_sec=10.0,
        status="ready",
        calibration=cal,
    )
    store.upsert_match(match)
    mdir = store.match_dir("m_pdf")
    mdir.mkdir(parents=True, exist_ok=True)
    store.match_video_path("m_pdf").write_bytes(b"mp4")
    (mdir / "points.json").write_text(
        json.dumps(
            dict(
                left="near",
                confirmed=True,
                winners=[dict(time=1.1, winner="me"), dict(time=5.1, winner="rival")],
            )
        ),
        encoding="utf-8",
    )
    fake_data = dict(
        signature="sig",
        bounces=[],
        poses=[],
        trail=[],
        scores=[],
        warnings=[],
        doubts=[],
        sides=["near", "near"],
        strokes=[],
        rallies=[
            dict(start=1.0, serve=1.1, end=3.0, hits=2),
            dict(start=5.0, serve=5.1, end=7.0, hits=4),
        ],
    )
    monkeypatch.setattr(analysis, "load", lambda *a, **kw: fake_data)

    with TestClient(app) as client:
        res = client.post(
            "/api/matches/m_pdf/report/pdf",
            json=dict(player_name="Juan", rival_name="Rival", anonymize=False, lang="es"),
        )
        assert res.status_code == 200
        assert res.headers["content-type"] == "application/pdf"
        assert "jornada-7-tramo-2-informe.pdf" in res.headers.get("content-disposition", "")
        assert res.content.startswith(b"%PDF-")

        res_anon = client.post(
            "/api/matches/m_pdf/report/pdf",
            json=dict(player_name="Juan", rival_name="Rival", anonymize=True, lang="en"),
        )
        assert res_anon.status_code == 200
        assert "informe-partido.pdf" in res_anon.headers.get("content-disposition", "")
        assert b"Juan" not in res_anon.content


def test_build_match_pdf_renders_spin_response_panel_es_and_en():
    rep = _sample_report()
    rep["spin_response"] = dict(
        vs_back=dict(
            n=20,
            top=dict(
                n=6,
                rallies=[0, 2],
                rallies_won=5,
                rallies_scored=6,
                by_kind=dict(forehand=4, backhand=2),
            ),
            back=dict(
                n=10,
                rallies=[1],
                rallies_won=5,
                rallies_scored=10,
                by_kind=dict(forehand=2, backhand=8),
            ),
            miss=dict(n=4, rallies=[1], rallies_won=0, rallies_scored=4, net=3, out=1, no_touch=0),
            other=dict(n=0, rallies=[], rallies_won=0, rallies_scored=0),
            pure_back_won=5,
            pure_back_scored=10,
        ),
        vs_top=dict(
            n=10,
            top=dict(
                n=7,
                rallies=[0],
                rallies_won=6,
                rallies_scored=7,
                by_kind=dict(forehand=5, backhand=2),
            ),
            back=dict(
                n=1,
                rallies=[1],
                rallies_won=0,
                rallies_scored=1,
                by_kind=dict(forehand=0, backhand=1),
            ),
            miss=dict(n=2, rallies=[1], rallies_won=0, rallies_scored=2, net=1, out=1, no_touch=0),
            other=dict(n=0, rallies=[], rallies_won=0, rallies_scored=0),
            pure_back_won=0,
            pure_back_scored=1,
        ),
        notes=[
            dict(
                id="back_lift_wins",
                lift_won=5,
                lift_scored=6,
                lift_pct=83,
                push_won=5,
                push_scored=10,
                push_pct=50,
            ),
            dict(id="top_solid", won=6, scored=7, pct=86),
        ],
    )
    for lang in ("es", "en"):
        pdf_bytes = pdf_report.build_match_pdf(rep, match_name="Liga", lang=lang)
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 15_000


def test_spin_response_panel_handles_extreme_ratios_and_partial_data():
    for top_n, back_n, miss_n in (
        (1, 200, 1),
        (200, 1, 1),
        (1, 1000, 1),
        (5, 0, 0),
        (0, 5, 0),
    ):
        rep = _sample_report()
        rep["spin_response"] = dict(
            vs_back=dict(
                n=top_n + back_n + miss_n,
                top=dict(n=top_n, rallies=[0], rallies_won=1, rallies_scored=1),
                back=dict(n=back_n, rallies=[1], rallies_won=1, rallies_scored=1),
                miss=dict(n=miss_n, rallies=[1], net=miss_n, out=0, no_touch=0),
                pure_back_won=1,
                pure_back_scored=1,
            ),
            # Partial vs_top with n < 5 and missing optional keys must degrade cleanly.
            vs_top=dict(n=2),
            notes=[],
        )
        pdf_bytes = pdf_report.build_match_pdf(rep, match_name="Extremo", lang="es")
        assert pdf_bytes.startswith(b"%PDF-")

    # Explicit spin_response=None must not recompute and must cleanly render heatmap fallback.
    rep_none = _sample_report()
    rep_none["spin_response"] = None
    pdf_none = pdf_report.build_match_pdf(rep_none, match_name="SinSpin", lang="en")
    assert pdf_none.startswith(b"%PDF-")
