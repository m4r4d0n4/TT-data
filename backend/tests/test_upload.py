from fastapi.testclient import TestClient

from tests.test_api import _wait
from tt_data.config import Settings
from tt_data.main import create_app


def test_upload(tmp_path, synthetic_video):
    settings = Settings.from_data_dir(tmp_path / "workspace")
    with TestClient(create_app(settings)) as client:
        headers = {"Content-Type": "application/octet-stream"}
        assert (
            client.post("/api/upload?name=x.txt", headers=headers, content=b"x").status_code == 415
        )
        result = client.post(
            "/api/upload?name=../x.mp4", headers=headers, content=synthetic_video.read_bytes()
        )
        assert result.status_code == 201
        data = result.json()
        assert data["source"]["title"] == "x.mp4"
        assert _wait(client, data["job"]["job_id"])["status"] == "completed"
        assert not (settings.sources_dir / "x.mp4").exists()
