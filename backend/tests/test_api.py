"""End-to-end API flow on a local synthetic video (no network, no GPU)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import H, W, draw_player
from tt_data.config import Settings
from tt_data.main import create_app
from tt_data.pipeline.player_finder import PersonDetector


class _NoDetector(PersonDetector):
    def __init__(self) -> None:
        super().__init__(weights=Path("/nonexistent"))

    @property
    def available(self) -> bool:
        return False


def _wait(client: TestClient, job_id: str, timeout: float = 60) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("job timeout")


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    app = create_app(Settings.from_data_dir(tmp_path / "data"), detector=_NoDetector())
    with TestClient(app) as c:
        yield c


def test_full_flow_local_video(client: TestClient, synthetic_video: Path) -> None:
    assert client.get("/api/health").json()["status"] == "ok"

    r = client.post("/api/sources", json={"url": str(synthetic_video), "proxy_height": 180})
    assert r.status_code == 201, r.text
    source_id = r.json()["source"]["id"]
    job = _wait(client, r.json()["job"]["job_id"])
    assert job["status"] == "completed", job
    src = client.get(f"/api/sources/{source_id}").json()
    assert src["proxy_ready"] and src["proxy_height"] == 180
    assert src["duration_sec"] == pytest.approx(40, abs=0.5)

    # Range streaming of the proxy (needed by <video> seeking).
    rng = client.get(f"/api/sources/{source_id}/proxy", headers={"Range": "bytes=0-99"})
    assert rng.status_code == 206 and len(rng.content) == 100

    frame = client.get(f"/api/sources/{source_id}/frame", params={"t": 15, "w": 160})
    assert frame.status_code == 200 and frame.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/sources/{source_id}/people", params={"t": 15}).json() == []

    # Mark the player at t=15 (sin(15)*10 ~ +6 px offset) and search.
    import numpy as np

    box = draw_player(np.zeros((H, W, 3), np.uint8), 130 + int(10 * np.sin(15.0)), 90)
    bbox = {"x1": box[0] / W, "y1": box[1] / H, "x2": box[2] / W, "y2": box[3] / H}
    r = client.post(
        f"/api/sources/{source_id}/find-player",
        json={
            "references": [{"reference_time_sec": 15, "bbox": bbox, "side": "near"}],
            "sample_interval_sec": 1.0,
            "min_segment_sec": 5,
            "merge_gap_sec": 3,
            "similarity_threshold": 0.9,
        },
    )
    assert r.status_code == 202, r.text
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "completed", job
    assert job["result"]["detector"] == "sliding-window"
    src = client.get(f"/api/sources/{source_id}").json()
    segs = src["detected_segments"]
    assert len(segs) == 1, segs
    assert segs[0]["start_sec"] == pytest.approx(10, abs=1.5)
    assert segs[0]["end_sec"] == pytest.approx(30, abs=1.5)
    assert src["player_references"][0]["side"] == "near"

    scan = client.get(f"/api/sources/{source_id}/scan").json()
    assert len(scan["samples"]) >= 35

    # Re-threshold without rescanning; very high threshold -> nothing.
    r = client.post(
        f"/api/sources/{source_id}/segments/recompute",
        json={"similarity_threshold": 0.95, "merge_gap_sec": 3, "min_segment_sec": 5},
    )
    assert r.status_code == 200
    r = client.post(
        f"/api/sources/{source_id}/segments/recompute",
        json={"similarity_threshold": 0.9, "merge_gap_sec": 3, "min_segment_sec": 5},
    )
    seg = r.json()["detected_segments"][0]

    # User review: tighten the interval and accept it.
    seg |= {"start_sec": 11.0, "end_sec": 29.0, "review": "accepted"}
    r = client.put(f"/api/sources/{source_id}/segments", json={"segments": [seg]})
    assert r.status_code == 200 and r.json()["detected_segments"][0]["start_sec"] == 11.0
    bad = seg | {"end_sec": 500.0}
    assert (
        client.put(f"/api/sources/{source_id}/segments", json={"segments": [bad]}).status_code
        == 422
    )

    # Extract only that interval at full resolution.
    r = client.post(
        "/api/matches",
        json={
            "source_id": source_id,
            "name": "Partido 1",
            "start_sec": 11,
            "end_sec": 29,
            "segment_id": seg["id"],
        },
    )
    assert r.status_code == 201, r.text
    match_id = r.json()["match"]["id"]
    job = _wait(client, r.json()["job"]["job_id"])
    assert job["status"] == "completed", job
    match = client.get(f"/api/matches/{match_id}").json()
    assert match["status"] == "ready" and match["width"] == W and match["height"] == H
    assert match["duration_sec"] == pytest.approx(18, abs=1.0)
    src = client.get(f"/api/sources/{source_id}").json()
    assert src["detected_segments"][0]["match_id"] == match_id

    # Calibration: table + scoreboard, previews and persistence.
    cfg = {
        "frame_time_sec": 2.0,
        "table_corners": [
            {"x": 100 / W, "y": 70 / H},  # first click = far left, then any order
            {"x": 250 / W, "y": 120 / H},
            {"x": 70 / W, "y": 120 / H},
            {"x": 220 / W, "y": 70 / H},
        ],
        "net_posts": [{"x": 0.3, "y": 0.4}, {"x": 0.75, "y": 0.4}],
        "scoreboard_corners": [
            {"x": 0.84, "y": 0.33},
            {"x": 0.94, "y": 0.33},
            {"x": 0.94, "y": 0.45},
            {"x": 0.84, "y": 0.45},
        ],
        "player_handedness": "right",
    }
    for kind in ("table", "overlay", "scoreboard"):
        r = client.post(f"/api/matches/{match_id}/calibration/preview?kind={kind}", json=cfg)
        assert r.status_code == 200, (kind, r.text)
        assert r.headers["content-type"] == "image/jpeg"
    r = client.put(f"/api/matches/{match_id}/calibration", json=cfg)
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["reprojection_error_px"] < 1e-3
    assert res["net_height_px"] is not None
    ordered = res["table_corners_ordered"]
    assert ordered[0]["x"] == pytest.approx(100 / W) and ordered[2]["x"] == pytest.approx(250 / W)
    saved = client.get(f"/api/matches/{match_id}").json()["calibration"]
    assert saved["table_corners"][0]["x"] == pytest.approx(100 / W)

    degenerate = cfg | {"table_corners": cfg["table_corners"][:2] * 2}
    assert client.put(f"/api/matches/{match_id}/calibration", json=degenerate).status_code == 422

    # Deleting the match unlinks the segment.
    renamed = client.patch(f"/api/matches/{match_id}", json={"name": "Contra Ana"})
    assert renamed.json()["name"] == "Contra Ana"
    assert client.get(f"/api/matches/{match_id}").json()["calibration"] == saved
    toggled = client.patch(f"/api/matches/{match_id}", json={"scenes_gaps": False})
    assert toggled.status_code == 200
    assert toggled.json()["scenes_gaps"] is False and toggled.json()["name"] == "Contra Ana"
    assert client.patch(f"/api/matches/{match_id}", json={}).status_code == 422
    assert client.patch(f"/api/matches/{match_id}", json={"name": ""}).status_code == 422

    assert client.delete(f"/api/matches/{match_id}").status_code == 204
    src = client.get(f"/api/sources/{source_id}").json()
    assert src["detected_segments"][0]["match_id"] is None


def test_errors(client: TestClient) -> None:
    assert client.post("/api/sources", json={"url": "/no/such/file.mp4"}).status_code == 400
    assert client.get("/api/sources/nope").status_code == 404
    assert client.get("/api/matches/nope").status_code == 404
    assert client.get("/api/jobs/nope").status_code == 404
    r = client.post(
        "/api/matches", json={"source_id": "x", "name": "a", "start_sec": 10, "end_sec": 5}
    )
    assert r.status_code == 422


def test_health_reports_mps_accelerator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tt_data import device

    monkeypatch.setattr(device, "gpu_info", lambda: (True, "Apple M4 (MPS)"))
    app = create_app(Settings.from_data_dir(tmp_path / "data"), detector=_NoDetector())
    with TestClient(app) as client:
        data = client.get("/api/health").json()
        assert data["gpu_available"] is True
        assert data["gpu_name"] == "Apple M4 (MPS)"
