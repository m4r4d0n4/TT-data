"""End-to-end tests for the offline instant demo match."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.pipeline import demo


def test_demo_match_end_to_end_and_idempotent(tmp_path) -> None:
    """POST /api/demo creates a complete offline match (report, spin, 3D, PDF, frame)."""
    settings = Settings.from_data_dir(tmp_path)
    # Simulate a host with SMPLer-X installed to ensure demo never queues body jobs.
    bodies_ready = tmp_path / "tools" / "bodies" / "ready"
    bodies_ready.parent.mkdir(parents=True, exist_ok=True)
    bodies_ready.write_text("ok", encoding="utf-8")

    app = create_app(settings=settings)
    with TestClient(app) as client:
        r = client.post("/api/demo")
        assert r.status_code == 200, r.text
        match = r.json()
        assert match["id"] == demo.DEMO_MATCH_ID
        assert match["status"] == "ready"
        assert match["scenes_gaps"] is False
        assert match["calibration"] is not None
        # Verify virtual camera projection is right-side up (near table corners below far corners).
        corners = match["calibration"]["table_corners"]
        assert corners[2]["y"] > corners[1]["y"] and corners[3]["y"] > corners[0]["y"]
        assert corners[1]["x"] > corners[0]["x"] and corners[2]["x"] > corners[3]["x"]

        video = settings.matches_dir / demo.DEMO_MATCH_ID / "match.mp4"
        assert video.is_file()
        first_mtime = video.stat().st_mtime_ns

        # Second call is idempotent and reuses the existing video without regenerating.
        r2 = client.post("/api/demo")
        assert r2.status_code == 200
        assert video.stat().st_mtime_ns == first_mtime

        # Analysis endpoint sees everything ready immediately (no background job).
        ana = client.post(f"/api/matches/{demo.DEMO_MATCH_ID}/analysis")
        assert ana.status_code == 200
        ana_body = ana.json()
        assert ana_body["job"] is None
        assert len(ana_body["rallies"]) == 56

        # Full tactical report: confirmed 3-set score, priorities, strength, spin response.
        rep_r = client.get(f"/api/matches/{demo.DEMO_MATCH_ID}/report")
        assert rep_r.status_code == 200, rep_r.text
        rep = rep_r.json()
        assert rep["confirmed"] is True
        assert rep["games"] == [[11, 8], [8, 11], [11, 7]]
        assert rep["focus_status"] == "ok"
        assert len(rep["focus"]) >= 2
        assert rep["strength"] is not None
        assert rep["opening"]["has_shots"] is True
        sr = rep["spin_response"]
        assert sr is not None
        assert sr["vs_back"]["n"] >= 20
        assert sr["vs_top"]["n"] >= 20
        assert len(sr["notes"]) >= 1
        speeds = [s["speed"] for s in rep["shots"] if s.get("speed")]
        assert speeds and max(speeds) >= 60

        # 3D scenes are ready in ball-only mode with zero pending body jobs.
        sc_r = client.get(f"/api/matches/{demo.DEMO_MATCH_ID}/scenes")
        assert sc_r.status_code == 200
        sc = sc_r.json()
        assert sc["state"] == "done"
        assert sc["pending"] == 0
        assert len(sc["ball_ready"]) == 56

        one_r = client.get(f"/api/matches/{demo.DEMO_MATCH_ID}/scenes/0")
        assert one_r.status_code == 200
        one = one_r.json()
        assert one["ball"] and one["events"] and one["camera"]

        # Thumbnail frame JPEG works.
        frame_r = client.get(f"/api/matches/{demo.DEMO_MATCH_ID}/frame?t=1.0&w=320")
        assert frame_r.status_code == 200
        assert frame_r.headers["content-type"] == "image/jpeg"
        assert frame_r.content.startswith(b"\xff\xd8")

        # 2-page PDF match report works.
        pdf_r = client.post(
            f"/api/matches/{demo.DEMO_MATCH_ID}/report/pdf",
            json={"player_name": "Demo", "rival_name": "Rival", "lang": "es"},
        )
        assert pdf_r.status_code == 200
        assert pdf_r.content.startswith(b"%PDF-")
        assert len(re.findall(rb"/Type\s*/Page\b", pdf_r.content)) == 2

        # Coach plan works with the demo match.
        coach_r = client.get("/api/coach/plan?lang=en")
        assert coach_r.status_code == 200
        assert coach_r.json()["match_count"] == 1

        # Deleting and recreating works cleanly.
        del_r = client.delete(f"/api/matches/{demo.DEMO_MATCH_ID}")
        assert del_r.status_code == 204
        assert not video.exists()

        re_r = client.post("/api/demo")
        assert re_r.status_code == 200
        assert video.is_file()
