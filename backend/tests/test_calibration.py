from __future__ import annotations

import numpy as np
import pytest

from tt_data.pipeline import calibration as cal

CORNERS = [(0.30, 0.40), (0.70, 0.40), (0.85, 0.80), (0.15, 0.80)]


def test_homography_maps_corners_to_ittf_dimensions() -> None:
    c = cal.TableCalibration.from_corners(CORNERS, 1920, 1080)
    cm = c.image_to_cm(CORNERS)
    np.testing.assert_allclose(cm, cal.TABLE_CORNERS_CM, atol=1e-6)
    assert c.reprojection_error_px(CORNERS) < 1e-6
    back = c.cm_to_image_norm([(cal.TABLE_WIDTH_CM / 2, cal.NET_Y_CM)])[0]
    # Perspective: the net line is above the image midpoint of the near/far edges.
    assert 0.40 < back[1] < 0.60


def test_clockwise_from_first_keeps_first_click_as_far_left() -> None:
    # Any click order (even a crossed one) becomes clockwise from the first click.
    shuffled = [CORNERS[0], CORNERS[2], CORNERS[1], CORNERS[3]]
    assert cal.clockwise_from_first(shuffled) == CORNERS
    counter_clockwise = [CORNERS[0], CORNERS[3], CORNERS[2], CORNERS[1]]
    assert cal.clockwise_from_first(counter_clockwise) == CORNERS
    # Starting elsewhere rotates the assignment (side-on camera: far end on the left).
    rotated = cal.clockwise_from_first([CORNERS[3], CORNERS[1], CORNERS[0], CORNERS[2]])
    assert rotated == [CORNERS[3], CORNERS[0], CORNERS[1], CORNERS[2]]


def test_side_on_view_maps_left_edge_to_far_end() -> None:
    # Camera beside the table: the far end is the short edge on the left of the image.
    side_on = [(0.30, 0.45), (0.55, 0.42), (0.65, 0.52), (0.34, 0.54)]
    far_left, far_right, near_right, near_left = side_on[3], side_on[0], side_on[1], side_on[2]
    corners = cal.clockwise_from_first([far_left, near_right, far_right, near_left])
    assert corners == [far_left, far_right, near_right, near_left]
    c = cal.TableCalibration.from_corners(corners, 1920, 1080)
    ends = c.image_to_cm([far_left, near_right])
    np.testing.assert_allclose(ends, [[0, 0], [152.5, 274]], atol=1e-3)


def test_order_by_position_for_scoreboards() -> None:
    shuffled = [CORNERS[2], CORNERS[0], CORNERS[3], CORNERS[1]]
    assert cal.order_by_position(shuffled) == CORNERS


def test_invalid_quads_are_rejected() -> None:
    bowtie = [(0.3, 0.4), (0.7, 0.4), (0.15, 0.8), (0.85, 0.8)]
    with pytest.raises(ValueError):
        cal.TableCalibration.from_corners(bowtie, 1920, 1080)
    with pytest.raises(ValueError):
        cal.clockwise_from_first([(0.1, 0.1)] * 3)


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (10, 130, {"half": "far", "depth": "short", "width": "left"}),
        (76, 274, {"half": "near", "depth": "long", "width": "center"}),
        (150, 137 + 60, {"half": "near", "depth": "mid", "width": "right"}),
        (76, 20, {"half": "far", "depth": "long", "width": "center"}),
    ],
)
def test_zone_of(x: float, y: float, expected: dict[str, str]) -> None:
    assert cal.zone_of(x, y) == expected


def test_zone_outside_table() -> None:
    assert cal.zone_of(-1, 10) is None
    assert cal.zone_of(10, 300) is None


def test_rectify_table_is_top_down_and_sized() -> None:
    frame = np.zeros((1080, 1920, 3), np.uint8)
    pts = (np.array(CORNERS) * [1920, 1080]).astype(np.int32)
    import cv2

    cv2.fillPoly(frame, [pts], (200, 100, 50))
    c = cal.TableCalibration.from_corners(CORNERS, 1920, 1080)
    out = cal.rectify_table(frame, c, px_per_cm=2.0, margin_cm=20)
    assert out.shape[:2] == (round((274 + 40) * 2), round((152.5 + 40) * 2))
    # Centre of each half is table colour, margins are black.
    assert out[int((20 + 68) * 2), int((20 + 76) * 2)].tolist() == [200, 100, 50]
    assert out[5, 5].tolist() == [0, 0, 0]


def test_rectify_table_handles_proxy_resolution_frame() -> None:
    c = cal.TableCalibration.from_corners(CORNERS, 1920, 1080)
    small = np.zeros((360, 640, 3), np.uint8)
    out = cal.rectify_table(small, c)
    assert out.ndim == 3


def test_rectify_quad_scoreboard_aspect() -> None:
    frame = np.zeros((360, 640, 3), np.uint8)
    quad = [(0.5, 0.1), (0.7, 0.12), (0.7, 0.22), (0.5, 0.2)]
    out = cal.rectify_quad(frame, quad, out_height=100)
    assert out.shape[0] == 100
    # 0.2 x 640 px wide over ~0.1 x 360 px tall -> aspect ~3.6
    assert 3.2 < out.shape[1] / out.shape[0] < 3.9


def test_net_height_px() -> None:
    c = cal.TableCalibration.from_corners(CORNERS, 1920, 1080)
    left, right = c.cm_to_image_norm(
        [(-cal.NET_POST_OFFSET_CM, cal.NET_Y_CM), (cal.TABLE_WIDTH_CM + 15.25, cal.NET_Y_CM)]
    )
    tops = [(left[0], left[1] - 0.05), (right[0], right[1] - 0.05)]
    assert cal.net_height_px(c, tops) == pytest.approx(0.05 * 1080, rel=1e-6)
