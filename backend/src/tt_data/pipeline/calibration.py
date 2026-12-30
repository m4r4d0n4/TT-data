"""Table / scoreboard calibration: ITTF homography, zones and rectified previews.

Image points are normalised ``[0, 1]``; table coordinates are in centimetres with the
convention of docs/DESIGN.md §3 (X across 0..152.5, Y along 0..274, 0 = far end).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

TABLE_WIDTH_CM = 152.5
TABLE_LENGTH_CM = 274.0
NET_Y_CM = TABLE_LENGTH_CM / 2
NET_HEIGHT_CM = 15.25
NET_POST_OFFSET_CM = 15.25

# far_left, far_right, near_right, near_left
TABLE_CORNERS_CM = np.array(
    [[0.0, 0.0], [TABLE_WIDTH_CM, 0.0], [TABLE_WIDTH_CM, TABLE_LENGTH_CM], [0.0, TABLE_LENGTH_CM]],
    dtype=np.float64,
)

DEPTH_BANDS = (("short", 0.0, 45.0), ("mid", 45.0, 95.0), ("long", 95.0, NET_Y_CM))
WIDTH_BANDS = (
    ("left", 0.0, TABLE_WIDTH_CM / 3),
    ("center", TABLE_WIDTH_CM / 3, 2 * TABLE_WIDTH_CM / 3),
    ("right", 2 * TABLE_WIDTH_CM / 3, TABLE_WIDTH_CM),
)

PointSeq = Sequence[tuple[float, float]]


def norm_to_px(points: PointSeq, width: int, height: int) -> np.ndarray:
    return np.array([[x * width, y * height] for x, y in points], dtype=np.float64)


def order_by_position(points: PointSeq) -> list[tuple[float, float]]:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left (by image position).

    Fine for roughly frontal quads such as a scoreboard.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError("Se necesitan exactamente 4 puntos")
    by_y = pts[np.argsort(pts[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    ordered = [top[0], top[1], bottom[1], bottom[0]]
    return [(float(p[0]), float(p[1])) for p in ordered]


def clockwise_from_first(points: PointSeq) -> list[tuple[float, float]]:
    """Table corners in on-screen clockwise order, starting at the first point given.

    The first point is taken as ``far_left``; going clockwise on screen gives far_right,
    near_right and near_left (the ITTF frame is not mirrored). Position-based ordering
    is wrong when the camera sees the table from the side, so the user's first click
    (or the UI's "rotate" button) decides which edge is the far end.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError("Se necesitan exactamente 4 puntos")
    centre = pts.mean(axis=0)
    # Image y grows downwards, so increasing atan2(dy, dx) is clockwise on screen.
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    order = list(np.argsort(angles))
    k = order.index(0)
    order = order[k:] + order[:k]
    return [(float(pts[i, 0]), float(pts[i, 1])) for i in order]


def validate_quad(points_px: np.ndarray) -> None:
    contour = points_px.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        raise ValueError("Las 4 esquinas no forman un cuadrilátero convexo")
    if cv2.contourArea(contour) < 100:
        raise ValueError("El cuadrilátero es demasiado pequeño")


@dataclass(frozen=True)
class TableCalibration:
    """Homographies between pixel space of a given frame size and table centimetres."""

    image_to_table: np.ndarray
    table_to_image: np.ndarray
    width: int
    height: int

    @classmethod
    def from_corners(cls, corners_norm: PointSeq, width: int, height: int) -> TableCalibration:
        src = norm_to_px(corners_norm, width, height)
        validate_quad(src)
        h, _ = cv2.findHomography(src, TABLE_CORNERS_CM)
        if h is None:
            raise ValueError("No se pudo calcular la homografía de la mesa")
        return cls(image_to_table=h, table_to_image=np.linalg.inv(h), width=width, height=height)

    def image_to_cm(self, points_norm: PointSeq) -> np.ndarray:
        px = norm_to_px(points_norm, self.width, self.height).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(px, self.image_to_table).reshape(-1, 2)

    def cm_to_image_norm(self, points_cm: PointSeq) -> np.ndarray:
        pts = np.asarray(points_cm, dtype=np.float64).reshape(-1, 1, 2)
        px = cv2.perspectiveTransform(pts, self.table_to_image).reshape(-1, 2)
        return px / np.array([self.width, self.height])

    def reprojection_error_px(self, corners_norm: PointSeq) -> float:
        back = self.cm_to_image_norm(TABLE_CORNERS_CM) * np.array([self.width, self.height])
        src = norm_to_px(corners_norm, self.width, self.height)
        return float(np.abs(back - src).max())


def zone_of(x_cm: float, y_cm: float) -> dict[str, str] | None:
    """Half (far/near), depth band from the net and width band for a table point."""
    if not (0 <= x_cm <= TABLE_WIDTH_CM and 0 <= y_cm <= TABLE_LENGTH_CM):
        return None
    half = "far" if y_cm < NET_Y_CM else "near"
    dist_net = abs(y_cm - NET_Y_CM)
    depth = next(name for name, a, b in DEPTH_BANDS if a <= dist_net <= b)
    width = next(name for name, a, b in WIDTH_BANDS if a <= x_cm <= b)
    return {"half": half, "depth": depth, "width": width}


def rectify_table(
    frame_bgr: np.ndarray, calib: TableCalibration, px_per_cm: float = 3.0, margin_cm: float = 30
) -> np.ndarray:
    """Top-down view of the table (far end at the top) with ITTF zones drawn."""
    w = int(round((TABLE_WIDTH_CM + 2 * margin_cm) * px_per_cm))
    h = int(round((TABLE_LENGTH_CM + 2 * margin_cm) * px_per_cm))
    scale_frame = np.diag([frame_bgr.shape[1] / calib.width, frame_bgr.shape[0] / calib.height, 1])
    to_out = np.array(
        [[px_per_cm, 0, margin_cm * px_per_cm], [0, px_per_cm, margin_cm * px_per_cm], [0, 0, 1]]
    )
    m = to_out @ calib.image_to_table @ np.linalg.inv(scale_frame)
    out = cv2.warpPerspective(frame_bgr, m, (w, h), flags=cv2.INTER_LINEAR)

    def p(x: float, y: float) -> tuple[int, int]:
        return int(round((x + margin_cm) * px_per_cm)), int(round((y + margin_cm) * px_per_cm))

    white, yellow = (255, 255, 255), (0, 220, 255)
    cv2.rectangle(out, p(0, 0), p(TABLE_WIDTH_CM, TABLE_LENGTH_CM), white, 2)
    cv2.line(out, p(0, NET_Y_CM), p(TABLE_WIDTH_CM, NET_Y_CM), yellow, 2)
    for _, _, b in WIDTH_BANDS[:-1]:
        cv2.line(out, p(b, 0), p(b, TABLE_LENGTH_CM), white, 1)
    for _, a, _ in DEPTH_BANDS[1:]:
        for y in (NET_Y_CM - a, NET_Y_CM + a):
            cv2.line(out, p(0, y), p(TABLE_WIDTH_CM, y), white, 1)
    return out


def overlay_table(frame_bgr: np.ndarray, calib: TableCalibration) -> np.ndarray:
    """Project the ITTF grid back onto the camera frame to check the calibration."""
    out = frame_bgr.copy()
    fw, fh = frame_bgr.shape[1], frame_bgr.shape[0]

    def line(a: tuple[float, float], b: tuple[float, float], color, thick: int) -> None:  # noqa: ANN001
        pts = calib.cm_to_image_norm([a, b]) * np.array([fw, fh])
        cv2.line(
            out, tuple(pts[0].astype(int)), tuple(pts[1].astype(int)), color, thick, cv2.LINE_AA
        )

    green, yellow = (80, 255, 80), (0, 220, 255)
    corners = [tuple(c) for c in TABLE_CORNERS_CM]
    for i in range(4):
        line(corners[i], corners[(i + 1) % 4], green, 2)
    line((0, NET_Y_CM), (TABLE_WIDTH_CM, NET_Y_CM), yellow, 2)
    for _, _, b in WIDTH_BANDS[:-1]:
        line((b, 0), (b, TABLE_LENGTH_CM), green, 1)
    for _, a, _ in DEPTH_BANDS[1:]:
        for y in (NET_Y_CM - a, NET_Y_CM + a):
            line((0, y), (TABLE_WIDTH_CM, y), green, 1)
    return out


def rectify_quad(
    frame_bgr: np.ndarray, corners_norm: PointSeq, out_height: int = 160
) -> np.ndarray:
    """Straighten an arbitrary quadrilateral (e.g. the scoreboard), keeping its aspect.

    Corners are ordered automatically (top-left, top-right, bottom-right, bottom-left).
    """
    fh, fw = frame_bgr.shape[:2]
    src = norm_to_px(order_by_position(corners_norm), fw, fh)
    validate_quad(src)
    top = np.linalg.norm(src[1] - src[0])
    bottom = np.linalg.norm(src[2] - src[3])
    left = np.linalg.norm(src[3] - src[0])
    right = np.linalg.norm(src[2] - src[1])
    aspect = max(1e-3, (top + bottom) / 2) / max(1e-3, (left + right) / 2)
    out_w = max(16, int(round(out_height * aspect)))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_height - 1], [0, out_height - 1]])
    m = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    return cv2.warpPerspective(frame_bgr, m, (out_w, out_height), flags=cv2.INTER_CUBIC)


def net_height_px(calib: TableCalibration, net_posts_norm: PointSeq) -> float | None:
    """Average pixel height of the net from the post tops to the net line (scale reference)."""
    if len(net_posts_norm) != 2:
        return None
    # Net posts stand 15.25 cm outside each side line.
    base = calib.cm_to_image_norm(
        [(-NET_POST_OFFSET_CM, NET_Y_CM), (TABLE_WIDTH_CM + NET_POST_OFFSET_CM, NET_Y_CM)]
    )
    tops = np.asarray(net_posts_norm, dtype=np.float64)
    # Pair each post top with the nearest net-line end.
    if np.linalg.norm(tops[0] - base[0]) > np.linalg.norm(tops[0] - base[1]):
        tops = tops[::-1]
    d = np.linalg.norm((tops - base) * np.array([calib.width, calib.height]), axis=1)
    return float(d.mean())
