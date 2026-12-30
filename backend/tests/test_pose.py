import numpy as np

from tt_data.pipeline.pose import describe


def test_dominant_arm_and_hidden_wrist():
    points = np.zeros((17, 3))
    points[[6, 8, 10]] = [[10, 10, 0.9], [10, 20, 0.9], [30, 20, 0.9]]
    pose = describe(points, 100, 50, True)
    assert pose["elbow"] == 90
    assert pose["joints"][10] == [0.3, 0.4]
    assert pose["leftKnee"] is None
    assert describe(points, 100, 50, False)["elbow"] is None
    points[10, 2] = 0.2
    assert describe(points, 100, 50, True)["elbow"] is None


def test_estimate_batch_calls_model_once_with_list_and_half(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tt_data.pipeline import pose

    pts = np.zeros((1, 17, 3), dtype=np.float32)
    pts[0, [5, 6, 7, 8, 9, 10]] = [10, 10, 0.9]
    calls = []

    class FakeModel:
        def predict(self, imgs, **kw):
            calls.append((len(imgs), kw))
            fake_data = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: pts))
            return [SimpleNamespace(keypoints=SimpleNamespace(data=fake_data)) for _ in imgs]

    monkeypatch.setattr(pose, "_load", lambda _: FakeModel())
    monkeypatch.setattr(pose, "_use_half", lambda: True)

    imgs = [np.zeros((50, 100, 3), dtype=np.uint8) for _ in range(3)]
    out = pose.estimate_batch(imgs, tmp_path, True, pose.BEST)
    assert len(out) == 3 and all(len(people) == 1 for people in out)
    assert calls == [(3, {"verbose": False, "conf": 0.4, "imgsz": 960, "half": True})]
    assert pose.estimate_batch([], tmp_path, True, pose.BEST) == []
