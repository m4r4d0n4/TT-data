"""Hawk-Eye style 2D ball trail, bounce impact rings, and shot telemetry pill overlays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tt_data.pipeline import flight, space, story, strokes
from tt_data.pipeline import report as report_mod

TRAIL_SEC = 0.28
TRAIL_STEPS = 16
BOUNCE_RING_SEC = 0.26
TELEMETRY_HOLD_SEC = 1.15

# BGR colors for OpenCV drawing (matching RGBA telemetry pill palette).
COLOR_TOP_BGR = (60, 146, 251)  # warm amber-orange (#fb923c)
COLOR_BACK_BGR = (248, 189, 56)  # electric cyan (#38bdf8)
COLOR_NEUTRAL_BGR = (71, 224, 253)  # bright gold (#fde047)

_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)


@dataclass(frozen=True)
class RallyOverlay:
    """Precomputed ball trajectory, bounce spots and shot telemetry for a single rally."""

    camera: space.Camera | None
    path: flight.Flight | None
    good_segments: tuple[tuple[float, float], ...]
    bounces: tuple[tuple[float, float, float], ...]  # (time, px, py)
    raw_points: np.ndarray  # (N, 3) of (time, px, py), sorted by time
    shots: tuple[dict, ...]  # sorted by time


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _BOLD_FONT_CANDIDATES:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_rally_overlays(
    rep: dict,
    *,
    told: dict | None = None,
    sides: list[str] | None = None,
    raw_trail: list[dict] | None = None,
    width: int = 1920,
    height: int = 1080,
) -> dict[int, RallyOverlay]:
    """Build per-rally trail & telemetry data from stored ``story.json`` and/or raw trail."""
    rallies = rep.get("rallies") or []
    shots_by_rally: dict[int, list[dict]] = {}
    for s in rep.get("shots") or ():
        shots_by_rally.setdefault(int(s["rally"]), []).append(s)
    for lst in shots_by_rally.values():
        lst.sort(key=lambda s: float(s["time"]))

    camera = story.camera_from(told["camera"]) if told and told.get("camera") else None
    told_rallies = told.get("rallies") if told else None

    all_raw = np.empty((0, 3), dtype=float)
    if raw_trail:
        pts = strokes.path_of(raw_trail)
        if pts:
            arr = np.asarray(pts, dtype=float)
            arr[:, 1] *= width
            arr[:, 2] *= height
            all_raw = arr

    overlays: dict[int, RallyOverlay] = {}
    for idx, r in enumerate(rallies):
        if r.get("winner") == "none":
            continue
        r_start, r_end = float(r["start"]) - 0.35, float(r["end"]) + 0.35
        path_obj: flight.Flight | None = None
        good_segs: list[tuple[float, float]] = []
        bounces: list[tuple[float, float, float]] = []

        if camera is not None and told_rallies and idx < len(told_rallies) and told_rallies[idx]:
            side = sides[idx] if sides and idx < len(sides) else None
            win_end = report_mod.end_of(r.get("winner"), side) if side else None
            tale, _ = story.pick(told_rallies[idx], win_end)
            if tale and tale.get("nodes"):
                path_obj = story.unpack(tale)
                checks = tale.get("checks") or []
                ts = path_obj.times
                for k in range(len(ts) - 1):
                    if k >= len(checks) or checks[k] != "wrong":
                        good_segs.append((float(ts[k]), float(ts[k + 1])))
                for node in tale["nodes"]:
                    ev = node.get("event") or node.get("kind")
                    if ev in ("bounce", "own") and node.get("at"):
                        pt_3d = np.array([node["at"]], dtype=float)
                        cam_pt = pt_3d @ camera.rotation.T + camera.translation
                        if cam_pt[0, 2] <= 5.0:
                            continue
                        pt_2d = camera.project(pt_3d)[0]
                        if (
                            -width * 0.2 <= pt_2d[0] <= width * 1.2
                            and -height * 0.2 <= pt_2d[1] <= height * 1.2
                        ):
                            bounces.append(
                                (float(node["time"]), float(pt_2d[0]), float(pt_2d[1]))
                            )

        if len(all_raw):
            mask = (all_raw[:, 0] >= r_start) & (all_raw[:, 0] <= r_end)
            raw_slice = all_raw[mask]
        else:
            raw_slice = np.empty((0, 3), dtype=float)

        overlays[idx] = RallyOverlay(
            camera=camera,
            path=path_obj,
            good_segments=tuple(good_segs),
            bounces=tuple(bounces),
            raw_points=raw_slice,
            shots=tuple(shots_by_rally.get(idx, ())),
        )
    return overlays


def active_shot_at(ov: RallyOverlay, t_abs: float) -> dict | None:
    """Return the most recent shot with speed or spin within the display hold window."""
    chosen: dict | None = None
    for s in ov.shots:
        st = float(s["time"])
        if st <= t_abs + 0.04:
            chosen = s
        else:
            break
    if chosen is None:
        return None
    if t_abs - float(chosen["time"]) > TELEMETRY_HOLD_SEC:
        return None
    if chosen.get("speed") is None and chosen.get("spin") is None:
        return None
    return chosen


def _spin_at(ov: RallyOverlay, t_abs: float) -> str | None:
    chosen: str | None = None
    for s in ov.shots:
        if float(s["time"]) <= t_abs + 0.04:
            chosen = s.get("spin")
        else:
            break
    return chosen


def _trail_color(spin: str | None) -> tuple[int, int, int]:
    if spin == "top":
        return COLOR_TOP_BGR
    if spin == "back":
        return COLOR_BACK_BGR
    return COLOR_NEUTRAL_BGR


def _sample_trail_pixels(
    ov: RallyOverlay, t_abs: float, width: int, height: int
) -> list[tuple[float, float, float]]:
    """Return ``(px, py, age_frac)`` points along the ball trail, newest last."""
    t_lo = t_abs - TRAIL_SEC
    if ov.path is not None and ov.camera is not None and ov.good_segments:
        sample_ts = np.linspace(t_lo, t_abs, TRAIL_STEPS)
        valid_ts = [
            t
            for t in sample_ts
            if any(a <= t <= b for a, b in ov.good_segments)
        ]
        if len(valid_ts) >= 2:
            ts_arr = np.asarray(valid_ts, dtype=float)
            pts_3d = ov.path.at(ts_arr)
            # Ensure points are in front of the camera before projection.
            cam_pts = np.atleast_2d(pts_3d) @ ov.camera.rotation.T + ov.camera.translation
            front = cam_pts[:, 2] > 5.0
            if np.count_nonzero(front) >= 2:
                pts_2d = ov.camera.project(pts_3d[front])
                ts_ok = ts_arr[front]
                out: list[tuple[float, float, float]] = []
                for (px, py), t in zip(pts_2d, ts_ok, strict=True):
                    if (
                        -width * 0.15 <= px <= width * 1.15
                        and -height * 0.15 <= py <= height * 1.15
                    ):
                        age = max(0.0, min(1.0, (t - t_lo) / TRAIL_SEC))
                        out.append((float(px), float(py), age))
                if len(out) >= 2:
                    return out

    # Fallback: raw WASB ball detections in the last TRAIL_SEC seconds.
    if len(ov.raw_points):
        mask = (ov.raw_points[:, 0] >= t_lo) & (ov.raw_points[:, 0] <= t_abs + 0.02)
        sub = ov.raw_points[mask]
        if len(sub) >= 2:
            return [
                (float(px), float(py), max(0.0, min(1.0, (float(t) - t_lo) / TRAIL_SEC)))
                for t, px, py in sub
            ]
    return []


def draw_ball_trail(frame_bgr: np.ndarray, ov: RallyOverlay, t_abs: float) -> None:
    """Draw an anti-aliased glowing Hawk-Eye ball trail and bounce impact ring in-place."""
    h, w = frame_bgr.shape[:2]
    scale = max(0.5, min(2.0, h / 1080.0))
    color = _trail_color(_spin_at(ov, t_abs))
    pts = _sample_trail_pixels(ov, t_abs, w, h)

    # Collect active bounce rings within BOUNCE_RING_SEC.
    rings: list[tuple[int, int, int, float]] = []
    for bt, bx, by in ov.bounces:
        dt = t_abs - bt
        if 0.0 <= dt <= BOUNCE_RING_SEC:
            frac = dt / BOUNCE_RING_SEC
            rad = max(3, int(round((7 + 22 * frac) * scale)))
            alpha = (1.0 - frac) * 0.80
            rings.append((int(round(bx)), int(round(by)), rad, alpha))

    if len(pts) < 2 and not rings:
        return

    # Compute tight ROI bounding box so alpha blending touches only a tiny slice of the frame.
    pad = int(round(36 * scale))
    xs = [p[0] for p in pts] + [r[0] for r in rings]
    ys = [p[1] for p in pts] + [r[1] for r in rings]
    x0 = max(0, int(min(xs)) - pad)
    y0 = max(0, int(min(ys)) - pad)
    x1 = min(w, int(max(xs)) + pad)
    y1 = min(h, int(max(ys)) + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return

    roi = frame_bgr[y0:y1, x0:x1]

    # Expanding translucent bounce rings on the table.
    for bx, by, rad, alpha in rings:
        layer = roi.copy()
        cv2.circle(
            layer,
            (bx - x0, by - y0),
            rad,
            (255, 255, 255),
            max(1, int(round(2.5 * scale))),
            cv2.LINE_AA,
        )
        cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    if len(pts) >= 2:
        # Outer soft glow pass + crisp tapered inner core pass.
        glow = roi.copy()
        core = roi.copy()
        max_jump = max(w, h) * 0.35
        for i in range(len(pts) - 1):
            ax, ay, _ = pts[i]
            bx, by, age = pts[i + 1]
            if abs(bx - ax) > max_jump or abs(by - ay) > max_jump:
                continue
            p1 = (int(round(ax)) - x0, int(round(ay)) - y0)
            p2 = (int(round(bx)) - x0, int(round(by)) - y0)
            w_glow = max(2, int(round((2.0 + 9.0 * age) * scale)))
            w_core = max(1, int(round((1.0 + 4.0 * age) * scale)))
            cv2.line(glow, p1, p2, color, w_glow, cv2.LINE_AA)
            cv2.line(core, p1, p2, (255, 255, 255), w_core, cv2.LINE_AA)

        cv2.addWeighted(glow, 0.42, roi, 0.58, 0.0, dst=roi)
        cv2.addWeighted(core, 0.72, roi, 0.28, 0.0, dst=roi)

        # Bright comet head on the latest ball position.
        hx, hy, head_age = pts[-1]
        if head_age >= 0.75:
            hc = (int(round(hx)) - x0, int(round(hy)) - y0)
            cv2.circle(roi, hc, max(3, int(round(6.5 * scale))), color, -1, cv2.LINE_AA)
            cv2.circle(roi, hc, max(2, int(round(3.5 * scale))), (255, 255, 255), -1, cv2.LINE_AA)


def render_telemetry_pill(
    speed: int | None,
    spin: str | None,
    mine: bool,
    video_height: int = 1080,
) -> np.ndarray:
    """Render a sleek broadcast shot-telemetry RGBA pill (e.g. ``78 km/h · LIFTADA``)."""
    scale = min(2.0, max(0.55, video_height / 1080.0))
    ss = 2
    k = scale * ss

    def px(v: float) -> int:
        return max(1, int(round(v * k)))

    font_speed = _load_bold_font(px(21))
    font_spin = _load_bold_font(px(15))
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))

    speed_txt = f"{speed} km/h" if speed is not None else ""
    spin_txt = "LIFTADA" if spin == "top" else "CORTADA" if spin == "back" else ""
    w_spd = probe.textbbox((0, 0), speed_txt, font=font_speed)[2] if speed_txt else 0
    w_spn = probe.textbbox((0, 0), spin_txt, font=font_spin)[2] if spin_txt else 0

    pad_x = px(14)
    dot_r = px(5)
    gap = px(10)
    pill_h = px(40)
    badge_pad_x = px(9)
    badge_w = (w_spn + badge_pad_x * 2) if spin_txt else 0

    total_w = pad_x + dot_r * 2 + gap
    if speed_txt:
        total_w += w_spd + (gap if spin_txt else 0)
    if spin_txt:
        total_w += badge_w
    total_w += pad_x

    img = Image.new("RGBA", (total_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        (0, 0, total_w - 1, pill_h - 1),
        radius=pill_h // 2,
        fill=(14, 19, 27, 224),
        outline=(255, 255, 255, 52),
        width=max(1, px(1.5)),
    )

    cy = pill_h // 2
    x = pad_x
    dot_fill = (16, 185, 129, 255) if mine else (224, 108, 58, 255)
    draw.ellipse((x, cy - dot_r, x + dot_r * 2, cy + dot_r), fill=dot_fill)
    x += dot_r * 2 + gap

    if speed_txt:
        draw.text((x, cy), speed_txt, fill=(248, 250, 252, 255), font=font_speed, anchor="lm")
        x += w_spd + gap

    if spin_txt:
        bh = px(24)
        by0 = cy - bh // 2
        badge_fill = (234, 88, 12, 235) if spin == "top" else (2, 132, 199, 235)
        draw.rounded_rectangle((x, by0, x + badge_w, by0 + bh), radius=bh // 2, fill=badge_fill)
        draw.text(
            (x + badge_w // 2, cy),
            spin_txt,
            fill=(255, 255, 255, 255),
            font=font_spin,
            anchor="mm",
        )

    out_w, out_h = max(1, total_w // ss), max(1, pill_h // ss)
    return np.asarray(img.resize((out_w, out_h), Image.Resampling.LANCZOS), dtype=np.uint8)


def alpha_paste_bgr(frame_bgr: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    """Alpha-composite an RGBA uint8 overlay onto a BGR frame in-place (bounds-safe)."""
    fh, fw = frame_bgr.shape[:2]
    oh, ow = rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(fw, x + ow), min(fh, y + oh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    patch = rgba[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
    alpha = patch[..., 3:4].astype(np.float32) / 255.0
    fg_bgr = patch[..., 2::-1].astype(np.float32)
    bg = frame_bgr[y0:y1, x0:x1].astype(np.float32)
    frame_bgr[y0:y1, x0:x1] = np.clip(fg_bgr * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)


def make_vertical_canvas(frame_bgr: np.ndarray, fg_w: int, fg_h: int) -> np.ndarray:
    """Place sharp court frame centered on a sleek darkened blurred 1080x1920 vertical canvas."""
    h, w = frame_bgr.shape[:2]
    # Fast blurred vertical background via small downscale + Gaussian blur + linear upscale.
    crop_w = max(2, min(w, int(round(h * 1080 / 1920))))
    cx0 = (w - crop_w) // 2
    cropped = frame_bgr[:, cx0 : cx0 + crop_w]
    small = cv2.resize(cropped, (135, 240), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (15, 15), 0)
    canvas = cv2.resize(blurred, (1080, 1920), interpolation=cv2.INTER_LINEAR)
    canvas = (canvas.astype(np.uint16) * 185 >> 8).astype(np.uint8)  # sleek darken ~0.72x

    sharp = cv2.resize(frame_bgr, (fg_w, fg_h), interpolation=cv2.INTER_AREA)
    ox = (1080 - fg_w) // 2
    oy = (1920 - fg_h) // 2
    canvas[oy : oy + fg_h, ox : ox + fg_w] = sharp
    return canvas
