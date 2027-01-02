"""Unit tests for the 3D bodies worker's MPS inference / CPU fitting split."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
import bodies  # noqa: E402


def _make_fake_multihmr2(calls: list[dict], skinning_calls: list[str]):
    class FakeBodyModel:
        bone_labels = ["root", "wrist.L", "wrist.R"]
        bone_parents = [-1, 0, 0]
        phenotype_labels = ["height"]
        local_change_labels = ["waist"]
        faces = torch.tensor([[0, 1, 2]], dtype=torch.int64)
        vertex_bone_weights = torch.ones((3, 1), dtype=torch.float32)
        vertex_bone_indices = torch.zeros((3, 1), dtype=torch.int64)

        def __call__(self, *, pose_parameters, phenotype_kwargs, local_changes_kwargs):
            return {
                "rest_bone_poses": pose_parameters,
                "rest_vertices": torch.zeros((1, 3, 3), dtype=torch.float32),
            }

    class FakeLowresBodyModel:
        def set_skinning_method(self, method: str):
            skinning_calls.append(method)

    class FakeEncoder:
        def forward(self, x):
            return SimpleNamespace(K=torch.eye(3).unsqueeze(0))

    class FakeNet:
        def __init__(self):
            self.encoder = FakeEncoder()
            self.full_body_decoder = SimpleNamespace(
                body_model=FakeBodyModel(),
                lowres_body_model=FakeLowresBodyModel(),
            )

        def __call__(self, images, conf_thresh=0.3, lowres=True):
            return [SimpleNamespace(persons="ok")]

    class FakeInferenceSession:
        def __init__(self, ckpt_path, device=None):
            calls.append({"ckpt_path": ckpt_path, "device": device})
            self.model = FakeNet()

    mod = types.ModuleType("multihmr2")
    mod.InferenceSession = FakeInferenceSession
    return mod


def test_fit_device_split_on_mps_and_unified_on_cuda_and_cpu():
    assert bodies.fit_device_for("cuda") == "cuda"
    assert bodies.fit_device_for("mps") == "cpu"
    assert bodies.fit_device_for("cpu") == "cpu"


@pytest.mark.parametrize(
    ("infer_dev", "expect_lbs"),
    [
        ("cuda", False),
        ("mps", True),
        ("cpu", False),
    ],
)
def test_model_init_uses_inference_session_and_sets_lbs_only_on_mps(
    monkeypatch, tmp_path, infer_dev, expect_lbs
):
    calls: list[dict] = []
    skinning_calls: list[str] = []
    tensor_devs: list[str | None] = []
    fake_mod = _make_fake_multihmr2(calls, skinning_calls)

    monkeypatch.setitem(sys.modules, "multihmr2", fake_mod)
    monkeypatch.setattr(bodies, "infer_device", infer_dev)
    monkeypatch.setattr(
        bodies,
        "tensor",
        lambda x, dev=None: (
            tensor_devs.append(dev) or torch.tensor(np.asarray(x), dtype=torch.float32)
        ),
    )

    model = bodies.Model(tmp_path)

    assert calls == [{"ckpt_path": str(tmp_path / "multihmr2.pt"), "device": infer_dev}]
    assert skinning_calls == (["lbs"] if expect_lbs else [])
    assert tensor_devs == [infer_dev, infer_dev]
    assert model.names == ["root", "wrist.L", "wrist.R"]


@pytest.mark.parametrize(
    ("infer_dev", "expect_autocast"),
    [
        ("cuda", True),
        ("mps", False),
        ("cpu", False),
    ],
)
def test_model_look_uses_cuda_autocast_only_on_cuda(
    monkeypatch, tmp_path, infer_dev, expect_autocast
):
    calls: list[dict] = []
    skinning_calls: list[str] = []
    autocast_args: list[tuple] = []
    fake_mod = _make_fake_multihmr2(calls, skinning_calls)

    class FakeAutocast:
        def __init__(self, *args, **kwargs):
            autocast_args.append((args, kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setitem(sys.modules, "multihmr2", fake_mod)
    monkeypatch.setattr(bodies, "infer_device", infer_dev)
    monkeypatch.setattr(
        bodies,
        "tensor",
        lambda x, dev=None: torch.tensor(np.asarray(x), dtype=torch.float32),
    )
    monkeypatch.setattr(torch.amp, "autocast", FakeAutocast)

    model = bodies.Model(tmp_path)
    crops = [torch.zeros((3, 8, 8), dtype=torch.float32)]
    cameras = [torch.eye(3, dtype=torch.float32)]
    out = model.look(crops, cameras)

    assert out == ["ok"]
    assert bool(autocast_args) is expect_autocast
    if expect_autocast:
        assert autocast_args[0][0] == ("cuda",)


def test_lens_crop_runs_on_frame_device(monkeypatch):
    monkeypatch.setattr(bodies, "device", "cpu")
    camera = {
        "rotation": np.eye(3).tolist(),
        "translation": [0.0, 0.0, 400.0],
        "focal": 1000.0,
        "bend": 0.0,
        "centre": [32.0, 32.0],
    }
    lens = bodies.Lens(camera, 64, 64)
    frame = torch.rand(3, 64, 64, dtype=torch.float32)

    cut, matrix = lens.crop(frame, (32.0, 32.0), 20.0)

    assert cut.shape == (3, bodies.CROP, bodies.CROP)
    assert cut.device == frame.device
    assert float(cut.min()) >= 0.0 and float(cut.max()) <= 1.0
    assert matrix.shape == (3, 3)
    assert matrix.device == frame.device


def test_closest_moves_j3d_to_lens_device(monkeypatch):
    monkeypatch.setattr(bodies, "device", "cpu")
    camera = {
        "rotation": np.eye(3).tolist(),
        "translation": [0.0, 0.0, 400.0],
        "focal": 1000.0,
        "bend": 0.0,
        "centre": [500.0, 500.0],
    }
    lens = bodies.Lens(camera, 1000, 1000)
    names = ["root", "wrist.L", "wrist.R"]
    # Two detected people: person 1 projects exactly to (500, 500), person 0 is far away.
    j3d = torch.tensor(
        [
            [[0.0, 0.0, 4.0], [2.0, 0.0, 4.0], [2.0, 0.0, 4.0]],
            [[0.0, 0.0, 4.0], [0.0, 0.0, 4.0], [0.0, 0.0, 4.0]],
        ],
        dtype=torch.float32,
    )
    persons = SimpleNamespace(num_person=2, j3d=j3d)
    joints = [None] * 17
    joints[9] = [500.0, 500.0]
    joints[10] = [500.0, 500.0]

    assert bodies.closest(persons, joints, lens, names, reach=200.0) == 1


def test_model_rest_moves_shape_to_infer_device(monkeypatch, tmp_path):
    calls: list[dict] = []
    skinning_calls: list[str] = []
    fake_mod = _make_fake_multihmr2(calls, skinning_calls)

    monkeypatch.setitem(sys.modules, "multihmr2", fake_mod)
    monkeypatch.setattr(bodies, "infer_device", "cpu")
    monkeypatch.setattr(
        bodies,
        "tensor",
        lambda x, dev=None: torch.tensor(np.asarray(x), dtype=torch.float32),
    )

    model = bodies.Model(tmp_path)

    moved_to: list[str] = []
    orig_shape = torch.tensor([0.5], dtype=torch.float32)

    class SpyShape:
        def to(self, dev):
            moved_to.append(dev)
            return orig_shape

    rest = model.rest(SpyShape())
    assert moved_to == ["cpu"]
    assert rest["joints"].shape == (3, 3)
    assert rest["vertices"].shape == (3, 3)


def test_watch_caps_batch_on_mps_and_empties_cache(monkeypatch):
    class FakeCapture:
        def __init__(self, _path):
            self.pos = -1

        def set(self, _prop, value):
            self.pos = int(value) - 1

        def grab(self):
            self.pos += 1
            return True

        def retrieve(self):
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def release(self):
            pass

    batches: list[int] = []
    emptied: list[str] = []

    class FakeModel:
        names = ["root", "wrist.L", "wrist.R"]

        def look(self, crops, cameras):
            batches.append(len(crops))
            return [SimpleNamespace(num_person=0) for _ in crops]

    monkeypatch.setattr(bodies.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(bodies, "infer_device", "cpu")
    monkeypatch.setattr(bodies, "device", "cpu")
    monkeypatch.setattr(bodies, "empty_cache", lambda: emptied.append("cleared"))

    camera = {
        "rotation": np.eye(3).tolist(),
        "translation": [0.0, 0.0, 400.0],
        "focal": 1000.0,
        "bend": 0.0,
        "centre": [32.0, 32.0],
    }
    lens = bodies.Lens(camera, 64, 64)
    plan = {"video": "fake.mp4", "fps": 30.0}
    joints = [None] * 17
    joints[9] = [32.0, 32.0]
    people = [{"time": i / 30.0, "joints": joints} for i in range(10)]
    wanted = [(i, "near", people) for i in range(10)]

    monkeypatch.setattr(bodies, "batch_size", lambda default, *, mps: min(default, mps))
    bodies.watch(FakeModel(), lens, plan, wanted)
    assert max(batches) == 4
    assert emptied == ["cleared"]

    batches.clear()
    emptied.clear()
    monkeypatch.setattr(bodies, "batch_size", lambda default, *, mps: default)
    bodies.watch(FakeModel(), lens, plan, wanted)
    assert batches[0] == bodies.BATCH
    assert emptied == ["cleared"]
