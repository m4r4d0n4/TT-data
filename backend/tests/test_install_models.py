import importlib.util
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "install_models.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("install_models", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_status_reports_installed_artifacts(tmp_path):
    mod = _load_script()
    assert all(not v for v in mod.model_status(tmp_path).values())

    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "utt-table.pt2").write_bytes(b"ok")
    spin_dir = tmp_path / "tools" / "spin_dl"
    spin_dir.mkdir(parents=True)
    (spin_dir / "bigru_best.pt").write_bytes(b"ok")
    (spin_dir / "pose_spin.npz").write_bytes(b"ok")

    status = mod.model_status(tmp_path)
    assert status["table"] is True
    assert status["wasb"] is False
    assert status["spin"] is True
    assert status["bodies"] is False
    assert status["rackets"] is False


def test_base_install_downloads_shared_zip_once_and_skips_existing(tmp_path, monkeypatch):
    mod = _load_script()
    downloads: list[Path] = []
    ran: list[tuple[str, list[str] | None]] = []

    monkeypatch.setattr(mod, "_has_torch", lambda: True)
    monkeypatch.setattr(
        mod,
        "_download_utt_zip",
        lambda dest: (downloads.append(dest), dest.write_bytes(b"zip"), dest)[-1],
    )
    monkeypatch.setattr(mod, "_run_script", lambda name, extra=None: ran.append((name, extra)))

    done = mod.install_selected(["table", "wasb", "spin"], data_dir=tmp_path)
    assert done == ["table", "wasb", "spin"]
    assert len(downloads) == 1
    assert ran[0][0] == "install_table.py" and ran[0][1] == [str(downloads[0])]
    assert ran[1][0] == "install_wasb.py" and ran[1][1] == [str(downloads[0])]
    assert ran[2] == ("install_spin.py", [])


def test_cpu_mode_skips_gpu_models_but_installs_spin(tmp_path, monkeypatch):
    mod = _load_script()
    ran: list[str] = []

    monkeypatch.setattr(mod, "_has_torch", lambda: False)
    monkeypatch.setattr(mod, "_run_script", lambda name, extra=None: ran.append(name))

    done = mod.install_selected(["table", "wasb", "spin"], data_dir=tmp_path)
    assert done == ["spin"]
    assert ran == ["install_spin.py"]


def test_rackets_skipped_when_bodies_not_installed(tmp_path, monkeypatch):
    mod = _load_script()
    ran: list[str] = []

    monkeypatch.setattr(mod, "_run_script", lambda name, extra=None: ran.append(name))
    done = mod.install_selected(["rackets"], data_dir=tmp_path)
    assert done == []
    assert ran == []
