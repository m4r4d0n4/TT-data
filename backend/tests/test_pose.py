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
