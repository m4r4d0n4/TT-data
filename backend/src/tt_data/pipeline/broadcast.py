"""Condensed broadcast-style match MP4 export with live TV scorebug and serve indicator."""

from __future__ import annotations

import contextlib
import logging
import math
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tt_data.pipeline import overlay, scene3d
from tt_data.pipeline.ingest import ffmpeg_exe
from tt_data.pipeline.reel import MIN_CLIP_SEC, safe_filename

logger = logging.getLogger(__name__)

MAX_EXPORT_SEC = 1800.0
PRE_PAD_SEC = 0.30
POST_PAD_SEC = 1.05
SCORE_DELAY_SEC = 0.15

_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)
_REG_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)


@dataclass(frozen=True)
class ScoreState:
    sets_me: int
    pts_me: int
    sets_rival: int
    pts_rival: int
    serving: bool | None
    set_num: int | None
    scored_by: str | None = None  # "me" | "rival" | None (highlights freshly scored point)


@dataclass(frozen=True)
class ExportClip:
    rally_index: int
    start: float
    end: float
    change_at: float
    pre: ScoreState | None
    post: ScoreState | None


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _BOLD_FONT_CANDIDATES if bold else _REG_FONT_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _truncate(text: str, limit: int = 18) -> str:
    clean = " ".join((text or "").split())
    if not clean:
        return "—"
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _is_set_finished(a: int, b: int) -> bool:
    return max(a, b) >= 11 and abs(a - b) >= 2


def _set_winner(games: list[list[int]], set_idx: int, pts_me: int, pts_rival: int) -> str | None:
    if set_idx < len(games) and len(games[set_idx]) == 2:
        g_me, g_rv = games[set_idx]
        if g_me > g_rv:
            return "me"
        if g_rv > g_me:
            return "rival"
    if pts_me > pts_rival:
        return "me"
    if pts_rival > pts_me:
        return "rival"
    return None


def timeline_of(
    report: dict,
    duration: float,
    show_score: bool = True,
) -> list[ExportClip]:
    """Build chronological rally clips with pre-rally and post-rally live TV score states."""
    indexed = [
        (orig_i, r)
        for orig_i, r in enumerate(report.get("rallies") or [])
        if r.get("winner") != "none"
    ]
    if not indexed:
        raise ValueError("No hay jugadas válidas para exportar")

    has_winners = any(r.get("winner") in ("me", "rival") for _, r in indexed)
    use_score = bool(show_score and has_winners)
    games: list[list[int]] = list(report.get("games") or [])

    # Sort chronologically just in case.
    ordered = sorted(indexed, key=lambda item: float(item[1]["start"]))
    sets_me = 0
    sets_rival = 0
    pts_me = 0
    pts_rival = 0
    cur_set: int | None = None
    set_idx = 0

    clips: list[ExportClip] = []
    for idx, (orig_i, r) in enumerate(ordered):
        pre_state: ScoreState | None = None
        post_state: ScoreState | None = None
        if use_score:
            r_set = r.get("set")
            if cur_set is not None and r_set is not None and r_set != cur_set:
                won_prev = _set_winner(games, set_idx, pts_me, pts_rival)
                if won_prev == "me":
                    sets_me += 1
                elif won_prev == "rival":
                    sets_rival += 1
                pts_me = 0
                pts_rival = 0
                set_idx += 1
            if r_set is not None:
                cur_set = int(r_set)

            serving = r.get("serving")
            pre_state = ScoreState(
                sets_me=sets_me,
                pts_me=pts_me,
                sets_rival=sets_rival,
                pts_rival=pts_rival,
                serving=serving,
                set_num=cur_set,
                scored_by=None,
            )

            winner = r.get("winner")
            if winner == "me":
                pts_me += 1
            elif winner == "rival":
                pts_rival += 1

            # Check if this rally ends the set (next rally starts a new set, or final set won).
            next_set = ordered[idx + 1][1].get("set") if idx + 1 < len(ordered) else None
            set_ended = (
                (next_set is not None and cur_set is not None and next_set != cur_set)
                or (idx + 1 == len(ordered) and _is_set_finished(pts_me, pts_rival))
            )
            won_now = _set_winner(games, set_idx, pts_me, pts_rival) if set_ended else None
            post_sets_me = sets_me + (1 if won_now == "me" else 0)
            post_sets_rv = sets_rival + (1 if won_now == "rival" else 0)
            post_state = ScoreState(
                sets_me=post_sets_me,
                pts_me=pts_me,
                sets_rival=post_sets_rv,
                pts_rival=pts_rival,
                serving=serving,
                set_num=cur_set,
                scored_by=winner if winner in ("me", "rival") else None,
            )

        raw_start = max(0.0, float(r["start"]) - PRE_PAD_SEC)
        raw_end = float(r["end"]) + POST_PAD_SEC
        if duration > 0:
            raw_end = min(raw_end, duration)
        if idx + 1 < len(ordered):
            next_start = max(0.0, float(ordered[idx + 1][1]["start"]) - PRE_PAD_SEC)
            raw_end = min(raw_end, next_start)
        if raw_end - raw_start < MIN_CLIP_SEC:
            continue

        clip_len = raw_end - raw_start
        change_at = max(0.05, min(clip_len - 0.12, float(r["end"]) - raw_start + SCORE_DELAY_SEC))
        clips.append(
            ExportClip(
                rally_index=orig_i,
                start=raw_start,
                end=raw_end,
                change_at=change_at,
                pre=pre_state,
                post=post_state,
            )
        )

    if not clips:
        raise ValueError("No hay jugadas válidas para exportar")
    total_sec = sum(c.end - c.start for c in clips)
    if total_sec > MAX_EXPORT_SEC:
        raise ValueError("El vídeo editado supera los 30 minutos de juego")
    return clips


def rank_best_rallies(
    report: dict,
    *,
    top_n: int = 8,
    only_won: bool = True,
    duration: float = 0.0,
) -> list[dict]:
    """Rank the most exciting rallies of a match using length, pace, topspins and clutch score."""
    rallies = report.get("rallies") or []
    clips = timeline_of(report, duration=duration, show_score=True)
    by_rally: dict[int, list[dict]] = {}
    for s in report.get("shots") or ():
        by_rally.setdefault(int(s["rally"]), []).append(s)

    has_my_wins = any(rallies[c.rally_index].get("winner") == "me" for c in clips)
    use_only_won = bool(only_won and has_my_wins)

    scored: list[dict] = []
    for clip in clips:
        r = rallies[clip.rally_index]
        winner = r.get("winner")
        if use_only_won and winner != "me":
            continue
        seq = by_rally.get(clip.rally_index, [])
        strokes = max(int(r.get("strokes") or 0), len(seq))
        rally_dur = max(0.0, float(r["end"]) - float(r["start"]))

        score = min(18, strokes) * 2.2 + min(12.0, rally_dur) * 0.6
        if strokes <= 2:
            score -= 4.0

        top_count = sum(1 for s in seq if s.get("spin") == "top")
        max_speed = max((int(s["speed"]) for s in seq if s.get("speed")), default=0)
        score += min(5, top_count) * 1.1
        if max_speed > 35:
            score += min(4.0, (max_speed - 35.0) / 18.0)

        if winner == "me" and strokes >= 3:
            last_mine = next((s for s in reversed(seq) if s.get("mine")), None)
            if last_mine and last_mine.get("ends") == "in":
                score += 1.5

        if clip.pre is not None:
            pts_hi = max(clip.pre.pts_me, clip.pre.pts_rival)
            if pts_hi >= 9 and abs(clip.pre.pts_me - clip.pre.pts_rival) <= 2:
                score += 2.5
            if (clip.pre.set_num or 0) >= 5 or (clip.pre.sets_me >= 2 and clip.pre.sets_rival >= 2):
                score += 1.5

        scored.append(
            dict(
                rally=clip.rally_index,
                start=r["start"],
                serve=r["serve"],
                end=r["end"],
                duration_sec=round(clip.end - clip.start, 1),
                strokes=strokes,
                max_speed=max_speed or None,
                topspins=top_count,
                set=r.get("set"),
                winner=winner,
                score=round(score, 2),
            )
        )

    scored.sort(
        key=lambda item: (item["score"], item["strokes"], item["duration_sec"]), reverse=True
    )
    return scored[: max(1, int(top_n))]


def render_scorebug(
    state: ScoreState,
    player_name: str,
    rival_name: str,
    video_height: int = 1080,
) -> Image.Image:
    """Render a crisp TV-broadcast-style RGBA scorebug (WTT / tennis aesthetic) at 2x AA."""
    scale = min(2.0, max(0.55, video_height / 1080.0))
    ss = 2  # 2x supersampling for sharp rounded edges and serve dot
    k = scale * ss

    def px(v: float) -> int:
        return max(1, int(round(v * k)))

    p_label = _truncate(player_name or "Tú", 18)
    r_label = _truncate(rival_name or "Rival", 18)

    font_name = _load_font(px(21), bold=True)
    font_sets = _load_font(px(21), bold=True)
    font_pts = _load_font(px(24), bold=True)
    font_hdr = _load_font(px(13), bold=True)

    # Measure widest player name so the card fits cleanly without clipping or wasted space.
    probe = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    w_p = probe.textbbox((0, 0), p_label, font=font_name)[2]
    w_r = probe.textbbox((0, 0), r_label, font=font_name)[2]
    name_w = max(px(135), min(px(260), max(w_p, w_r) + px(18)))

    strip_w = px(10)
    dot_col_w = px(26)
    sets_w = px(44)
    pts_w = px(54)
    pad_r = px(8)
    row_h = px(42)
    hdr_h = px(22) if state.set_num is not None else 0
    radius = px(10)

    total_w = strip_w + dot_col_w + name_w + sets_w + pts_w + pad_r
    total_h = hdr_h + row_h * 2

    img = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer frosted dark broadcast card
    draw.rounded_rectangle(
        (0, 0, total_w - 1, total_h - 1),
        radius=radius,
        fill=(14, 19, 27, 224),
        outline=(255, 255, 255, 48),
        width=max(1, px(1.5)),
    )

    # Optional crisp top set strip
    if hdr_h:
        draw.rounded_rectangle(
            (0, 0, total_w - 1, hdr_h + radius),
            radius=radius,
            fill=(24, 32, 45, 235),
        )
        draw.rectangle((0, hdr_h, total_w - 1, hdr_h + radius), fill=(14, 19, 27, 224))
        draw.line((0, hdr_h, total_w, hdr_h), fill=(255, 255, 255, 28), width=max(1, px(1)))
        hdr_text = f"SET {state.set_num}"
        draw.text(
            (strip_w + px(10), hdr_h // 2),
            hdr_text,
            fill=(165, 180, 198, 255),
            font=font_hdr,
            anchor="lm",
        )
        sets_cx = strip_w + dot_col_w + name_w + sets_w // 2
        pts_cx = strip_w + dot_col_w + name_w + sets_w + pts_w // 2
        draw.text(
            (sets_cx, hdr_h // 2), "SET", fill=(135, 150, 168, 255), font=font_hdr, anchor="mm"
        )
        draw.text(
            (pts_cx, hdr_h // 2), "PTS", fill=(135, 150, 168, 255), font=font_hdr, anchor="mm"
        )

    rows = (
        ("me", p_label, state.sets_me, state.pts_me, state.serving is True, (16, 185, 129, 255)),
        (
            "rival",
            r_label,
            state.sets_rival,
            state.pts_rival,
            state.serving is False,
            (224, 108, 58, 255),
        ),
    )

    for idx, (who, name, sets_val, pts_val, is_serving, accent) in enumerate(rows):
        y0 = hdr_h + idx * row_h
        y1 = y0 + row_h
        cy = (y0 + y1) // 2

        if idx == 1:
            draw.line(
                (strip_w, y0, total_w - pad_r, y0), fill=(255, 255, 255, 30), width=max(1, px(1))
            )

        # Left color accent bar inset cleanly inside the rounded border
        bar_pad = px(6)
        draw.rounded_rectangle(
            (px(5), y0 + bar_pad, px(9), y1 - bar_pad),
            radius=px(2),
            fill=accent,
        )

        # Serve indicator ball (warm yellow/amber ping-pong dot)
        if is_serving:
            dot_r = px(5.5)
            dot_cx = strip_w + dot_col_w // 2 + px(1)
            draw.ellipse(
                (dot_cx - dot_r, cy - dot_r, dot_cx + dot_r, cy + dot_r),
                fill=(251, 191, 36, 255),
                outline=(254, 243, 199, 220),
                width=max(1, px(1)),
            )

        # Player name
        name_x = strip_w + dot_col_w + px(2)
        name_color = (248, 250, 252, 255) if who == "me" else (226, 232, 240, 255)
        draw.text((name_x, cy), name, fill=name_color, font=font_name, anchor="lm")

        # Sets column box
        sets_x0 = strip_w + dot_col_w + name_w + px(3)
        sets_x1 = sets_x0 + sets_w - px(6)
        box_pad = px(5)
        draw.rounded_rectangle(
            (sets_x0, y0 + box_pad, sets_x1, y1 - box_pad),
            radius=px(5),
            fill=(30, 41, 56, 235),
        )
        draw.text(
            ((sets_x0 + sets_x1) // 2, cy),
            str(sets_val),
            fill=(203, 213, 225, 255),
            font=font_sets,
            anchor="mm",
        )

        # Points column box (bright highlight when this player just scored!)
        pts_x0 = strip_w + dot_col_w + name_w + sets_w + px(3)
        pts_x1 = pts_x0 + pts_w - px(4)
        just_scored = state.scored_by == who
        pts_fill = accent if just_scored else (241, 245, 249, 245)
        pts_ink = (255, 255, 255, 255) if just_scored else (15, 23, 42, 255)
        draw.rounded_rectangle(
            (pts_x0, y0 + box_pad, pts_x1, y1 - box_pad),
            radius=px(6),
            fill=pts_fill,
        )
        draw.text(
            ((pts_x0 + pts_x1) // 2, cy),
            str(pts_val),
            fill=pts_ink,
            font=font_pts,
            anchor="mm",
        )

    out_w, out_h = max(1, total_w // ss), max(1, total_h // ss)
    return img.resize((out_w, out_h), Image.Resampling.LANCZOS)


def _probe_video(source: Path) -> tuple[int, int, float, bool]:
    with av.open(str(source)) as container:
        duration = float(container.duration / 1_000_000) if container.duration else 0.0
        width, height = 1920, 1080
        if container.streams.video:
            stream = container.streams.video[0]
            width = int(stream.codec_context.width or width)
            height = int(stream.codec_context.height or height)
            if duration <= 0 and stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
        has_audio = len(container.streams.audio) > 0
    return width, height, duration, has_audio


def _run_ffmpeg(cmd: list[str], timeout_sec: float) -> None:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()
        tail = err[-1] if err else f"exit code {proc.returncode}"
        logger.warning("ffmpeg export failed (%s): %s", proc.returncode, tail)
        raise RuntimeError("No se pudo generar el vídeo")


def _render_clip_with_overlay(
    exe: str,
    source: Path,
    clip: ExportClip,
    part: Path,
    *,
    width: int,
    height: int,
    has_audio: bool,
    vertical: bool,
    fg_w: int,
    fg_h: int,
    vert_bug_y: int,
    margin: int,
    ov: overlay.RallyOverlay | None,
    draw_trail: bool,
    bullet_plan: scene3d.BulletTimePlan | None,
    bug_rgba_for: Callable[[ScoreState], np.ndarray],
    badge_3d_rgba: np.ndarray | None,
    tmp_dir: Path,
    deadline: float,
    check_cancelled: Callable[[], None] | None,
) -> None:
    """Decode one clip via PyAV, draw ball trail / optional 3D Bullet-Time / scorebug & pipe."""
    out_w = 1080 if vertical else max(2, width // 2 * 2)
    out_h = 1920 if vertical else max(2, height // 2 * 2)

    with av.open(str(source)) as container:
        if not container.streams.video:
            raise RuntimeError("No se pudo generar el vídeo")
        vstream = container.streams.video[0]
        rate = vstream.average_rate or vstream.guessed_rate
        out_fps = float(rate) if rate else 30.0
        if not (5.0 <= out_fps <= 240.0):
            out_fps = 30.0

        seek_sec = max(0.0, clip.start - 1.5)
        if seek_sec > 0.0:
            with contextlib.suppress(av.FFmpegError, OSError):
                container.seek(int(seek_sec * av.time_base))

        use_bt = (
            bullet_plan is not None
            and clip.start + 0.35 < bullet_plan.t_enter < bullet_plan.t_resume < clip.end - 0.25
        )
        n_in = max(2, int(round(scene3d.MORPH_IN_SEC * out_fps))) if use_bt else 0
        n_orb = max(4, int(round(scene3d.ORBIT_SEC * out_fps))) if use_bt else 0
        n_out = max(2, int(round(scene3d.MORPH_OUT_SEC * out_fps))) if use_bt else 0
        bt_frames = n_in + n_orb + n_out
        bt_dur = bt_frames / out_fps

        cmd = [
            exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{out_fps:.6f}",
            "-i",
            "pipe:0",
        ]
        container_start = (
            float(container.start_time / av.time_base)
            if container.start_time and container.start_time > 0
            else 0.0
        )
        audio_ss = max(0.0, clip.start - container_start)

        if has_audio and use_bt:
            assert bullet_plan is not None
            pre_dur = max(0.05, bullet_plan.t_enter - clip.start)
            post_dur = max(0.05, clip.end - bullet_plan.t_resume)
            post_ss = max(0.0, bullet_plan.t_resume - container_start)
            bt_wav = tmp_dir / f"bt_audio_{clip.rally_index}.wav"
            scene3d.write_bullet_time_audio(bt_wav, bt_dur)
            fade_d = min(0.16, pre_dur * 0.4)
            fade_st = max(0.0, pre_dur - fade_d)
            post_fade = min(0.16, post_dur * 0.4)
            cmd += [
                "-ss",
                f"{audio_ss:.3f}",
                "-t",
                f"{pre_dur:.3f}",
                "-i",
                str(source),
                "-i",
                str(bt_wav),
                "-ss",
                f"{post_ss:.3f}",
                "-t",
                f"{post_dur:.3f}",
                "-i",
                str(source),
                "-filter_complex",
                (
                    f"[1:a]aresample=48000,aformat=channel_layouts=stereo,"
                    f"afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}[a1];"
                    f"[2:a]aresample=48000,aformat=channel_layouts=stereo[a2];"
                    f"[3:a]aresample=48000,aformat=channel_layouts=stereo,"
                    f"afade=t=in:st=0:d={post_fade:.3f}[a3];"
                    f"[a1][a2][a3]concat=n=3:v=0:a=1[aout]"
                ),
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "128k",
                "-shortest",
            ]
        elif has_audio:
            cmd += [
                "-ss",
                f"{audio_ss:.3f}",
                "-t",
                f"{clip.end - clip.start:.3f}",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-b:a",
                "128k",
                "-shortest",
            ]
        else:
            cmd += ["-map", "0:v:0", "-an"]
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            "-movflags",
            "+faststart",
            str(part),
        ]

        has_bug = clip.pre is not None and clip.post is not None
        pre_bug = bug_rgba_for(clip.pre) if has_bug and clip.pre is not None else None
        post_bug = bug_rgba_for(clip.post) if has_bug and clip.post is not None else None
        max_real_frames = int(math.ceil((clip.end - clip.start) * out_fps)) + 12
        half_step = 0.5 / out_fps
        frames_written = 0
        real_seen = 0
        pipe_broken = False
        bt_state = "wait" if use_bt else "done"  # wait -> seek_resume -> done
        enter_frame: np.ndarray | None = None

        def compose_frame(
            bgr_in: np.ndarray,
            t_score_ref: float,
            *,
            show_3d_badge: bool = False,
            badge_alpha: float = 1.0,
        ) -> np.ndarray:
            if vertical:
                out_bgr = overlay.make_vertical_canvas(bgr_in, fg_w, fg_h)
            elif bgr_in.shape[1] != out_w or bgr_in.shape[0] != out_h:
                out_bgr = cv2.resize(bgr_in, (out_w, out_h), interpolation=cv2.INTER_AREA)
            else:
                out_bgr = bgr_in

            if show_3d_badge and badge_3d_rgba is not None and badge_alpha > 0.05:
                badge = badge_3d_rgba
                if badge_alpha < 0.99:
                    badge = badge.copy()
                    badge[..., 3] = np.clip(badge[..., 3] * badge_alpha, 0, 255).astype(np.uint8)
                ph, pw = badge.shape[:2]
                if vertical:
                    px = (1080 - pw) // 2
                    py = max(36, (1920 - fg_h) // 2 - ph - 32) if fg_h <= 1560 else 48
                else:
                    px = out_w - pw - margin
                    py = margin
                overlay.alpha_paste_bgr(out_bgr, badge, px, py)

            if has_bug and pre_bug is not None and post_bug is not None:
                bug = pre_bug if (t_score_ref - clip.start) < clip.change_at else post_bug
                bh, bw = bug.shape[:2]
                if vertical:
                    bx, by = (1080 - bw) // 2, vert_bug_y
                else:
                    bx, by = margin, out_h - bh - margin
                overlay.alpha_paste_bgr(out_bgr, bug, bx, by)
            return out_bgr

        def emit(frame_out: np.ndarray) -> bool:
            nonlocal frames_written, pipe_broken
            try:
                assert proc.stdin is not None
                proc.stdin.write(frame_out.tobytes())
            except BrokenPipeError:
                pipe_broken = True
                return False
            frames_written += 1
            return True

        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            try:
                assert proc.stdin is not None
                for frame in container.decode(video=0):
                    if (frames_written + real_seen) % 15 == 0:
                        if check_cancelled:
                            check_cancelled()
                        if time.monotonic() > deadline:
                            raise RuntimeError("No se pudo generar el vídeo")

                    if frame.pts is not None and vstream.time_base is not None:
                        t_abs = float(frame.pts * vstream.time_base)
                    elif frame.time is not None:
                        t_abs = float(frame.time)
                    else:
                        t_abs = clip.start + real_seen / out_fps

                    if t_abs < clip.start - half_step:
                        continue
                    if t_abs > clip.end + half_step or real_seen >= max_real_frames:
                        break
                    real_seen += 1

                    # Wait through the tiny slow-mo span to grab resume_frame cleanly
                    if bt_state == "seek_resume":
                        assert bullet_plan is not None
                        if t_abs < bullet_plan.t_resume - half_step:
                            continue
                        resume_bgr = frame.to_ndarray(format="bgr24")
                        if draw_trail and ov is not None:
                            overlay.draw_ball_trail(resume_bgr, ov, t_abs)
                        assert enter_frame is not None
                        fh, fw = enter_frame.shape[:2]
                        backdrop = scene3d.make_video_backdrop(enter_frame, fw, fh)
                        sc = bullet_plan.scene
                        bodies = bullet_plan.bodies if bullet_plan.style == "players" else None
                        p0, f0, fov0 = scene3d.orbit_camera_pose(sc["camera"], 0.0)

                        # Phase 1: seamless crossfade from real video into exact aligned 3D world
                        img3d_enter = scene3d.render_3d_frame(
                            sc, bodies, bullet_plan.t_enter, p0, f0, fov0, fw, fh, backdrop
                        )
                        for k in range(n_in):
                            if check_cancelled:
                                check_cancelled()
                            if time.monotonic() > deadline:
                                raise RuntimeError("No se pudo generar el vídeo")
                            a = scene3d.smoothstep((k + 1) / (n_in + 1))
                            blended = cv2.addWeighted(enter_frame, 1.0 - a, img3d_enter, a, 0.0)
                            if not emit(
                                compose_frame(
                                    blended, bullet_plan.t_enter, show_3d_badge=True, badge_alpha=a
                                )
                            ):
                                break
                        if pipe_broken:
                            break

                        # Phase 2: Matrix / Bullet-Time slow-mo 3D camera orbit
                        for k in range(n_orb):
                            if k % 5 == 0:
                                if check_cancelled:
                                    check_cancelled()
                                if time.monotonic() > deadline:
                                    raise RuntimeError("No se pudo generar el vídeo")
                            u = k / max(1, n_orb - 1)
                            t_sc = (
                                bullet_plan.t_enter
                                + (bullet_plan.t_resume - bullet_plan.t_enter) * u
                            )
                            pos, fwd, fov = scene3d.orbit_camera_pose(
                                sc["camera"], u, bullet_plan.orbit_deg,
                                camera_mode=bullet_plan.camera_mode, scene=sc,
                                t_scene=t_sc, aspect=fw / fh,
                            )
                            img3d = scene3d.render_3d_frame(
                                sc, bodies, t_sc, pos, fwd, fov, fw, fh, backdrop
                            )
                            if not emit(
                                compose_frame(img3d, bullet_plan.t_enter, show_3d_badge=True)
                            ):
                                break
                        if pipe_broken:
                            break

                        # Phase 3: seamless crossfade from aligned 3D world back to real video
                        img3d_exit = scene3d.render_3d_frame(
                            sc, bodies, bullet_plan.t_resume, p0, f0, fov0, fw, fh, backdrop
                        )
                        for k in range(n_out):
                            if check_cancelled:
                                check_cancelled()
                            if time.monotonic() > deadline:
                                raise RuntimeError("No se pudo generar el vídeo")
                            a = 1.0 - scene3d.smoothstep((k + 1) / (n_out + 1))
                            blended = cv2.addWeighted(resume_bgr, 1.0 - a, img3d_exit, a, 0.0)
                            if not emit(
                                compose_frame(
                                    blended,
                                    bullet_plan.t_resume,
                                    show_3d_badge=True,
                                    badge_alpha=a,
                                )
                            ):
                                break
                        if pipe_broken:
                            break

                        bt_state = "done"
                        enter_frame = None
                        if not emit(compose_frame(resume_bgr, t_abs)):
                            break
                        continue

                    bgr = frame.to_ndarray(format="bgr24")
                    if draw_trail and ov is not None:
                        overlay.draw_ball_trail(bgr, ov, t_abs)

                    if bt_state == "wait":
                        assert bullet_plan is not None
                        if t_abs >= bullet_plan.t_enter - half_step:
                            enter_frame = bgr.copy()
                            bt_state = "seek_resume"
                            continue

                    if not emit(compose_frame(bgr, t_abs)):
                        break

                with contextlib.suppress(OSError):
                    proc.stdin.close()

                remaining = max(5.0, deadline - time.monotonic())
                proc.wait(timeout=remaining)
                if pipe_broken or frames_written == 0 or proc.returncode != 0:
                    stderr_file.seek(0)
                    raw_err = stderr_file.read().decode("utf-8", errors="replace").strip()
                    err_lines = raw_err.splitlines()
                    tail = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
                    logger.warning(
                        "ffmpeg overlay pipe failed (frames=%s, rc=%s): %s",
                        frames_written,
                        proc.returncode,
                        tail,
                    )
                    raise RuntimeError("No se pudo generar el vídeo")
            finally:
                if proc.stdin and not proc.stdin.closed:
                    with contextlib.suppress(OSError):
                        proc.stdin.close()
                if proc.poll() is None:
                    proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5.0)


def _render_clips(
    source: Path,
    clips: list[ExportClip],
    dest: Path,
    *,
    width: int,
    height: int,
    has_audio: bool,
    player_name: str = "Tú",
    rival_name: str = "Rival",
    vertical: bool = False,
    show_trail: bool = False,
    overlays: dict[int, overlay.RallyOverlay] | None = None,
    bullet_plan: scene3d.BulletTimePlan | None = None,
    progress: Callable[[float, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    timeout_sec: float = 600.0,
    tmp_root: Path | None = None,
) -> dict:
    """Encode, composite optional scorebug, ball trail, 3D Bullet-Time & vertical 9:16 MP4."""
    exe = ffmpeg_exe()
    dest.parent.mkdir(parents=True, exist_ok=True)
    work_root = tmp_root or dest.parent
    work_root.mkdir(parents=True, exist_ok=True)
    total_sec = sum(c.end - c.start for c in clips)
    if bullet_plan is not None:
        total_sec += scene3d.MORPH_IN_SEC + scene3d.ORBIT_SEC + scene3d.MORPH_OUT_SEC
    use_trail = bool(show_trail and overlays)
    extra_bt = 45.0 if bullet_plan is not None else 0.0
    deadline = time.monotonic() + max(
        timeout_sec, 90.0 + total_sec * (2.5 if use_trail else 1.5) + extra_bt
    )
    bug_video_h = 1080 if vertical else height
    margin = max(14, int(round(36 * min(2.0, max(0.55, bug_video_h / 1080.0)))))

    # For 9:16 Reels/Shorts (1080x1920): preserve source aspect ratio (works for 16:9, 4:3,
    # square or vertical phone clips) centered over dark blurred backdrop.
    scale_fg = min(1080.0 / max(1, width), 1920.0 / max(1, height))
    fg_w = max(2, int(round(width * scale_fg)) // 2 * 2)
    fg_h = max(2, int(round(height * scale_fg)) // 2 * 2)
    vert_prefix = (
        f"[0:v]split[bg][fg];"
        f"[bg]scale=1080:1920:force_original_aspect_ratio=increase,"
        f"crop=1080:1920,boxblur=22:3,eq=brightness=-0.12[b];"
        f"[fg]scale={fg_w}:{fg_h}[f];"
        f"[b][f]overlay=(W-w)/2:(H-h)/2[base]"
    )
    vert_bug_y = min(1920 - 160, (1920 + fg_h) // 2 + 36) if fg_h <= 1560 else 1920 - 160

    with tempfile.TemporaryDirectory(prefix="tt-export-", dir=work_root) as tmp_str:
        tmp = Path(tmp_str)
        png_cache: dict[ScoreState, Path] = {}
        bug_rgba_cache: dict[ScoreState, np.ndarray] = {}
        badge_3d_rgba = (
            scene3d.render_3d_badge(video_height=bug_video_h) if bullet_plan is not None else None
        )

        def png_for(state: ScoreState) -> Path:
            hit = png_cache.get(state)
            if hit is not None:
                return hit
            out = tmp / f"bug_{len(png_cache):03d}.png"
            render_scorebug(state, player_name, rival_name, video_height=bug_video_h).save(
                out, "PNG"
            )
            png_cache[state] = out
            return out

        def bug_rgba_for(state: ScoreState) -> np.ndarray:
            hit = bug_rgba_cache.get(state)
            if hit is not None:
                return hit
            arr = np.asarray(
                render_scorebug(state, player_name, rival_name, video_height=bug_video_h),
                dtype=np.uint8,
            )
            bug_rgba_cache[state] = arr
            return arr

        part_paths: list[Path] = []
        total_clips = len(clips)
        for idx, clip in enumerate(clips):
            if check_cancelled:
                check_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                raise RuntimeError("No se pudo generar el vídeo")
            clip_bt = (
                bullet_plan
                if bullet_plan is not None and clip.rally_index == bullet_plan.rally_index
                else None
            )
            if progress:
                label = (
                    f"Animación 3D · jugada {idx + 1} de {total_clips}"
                    if clip_bt is not None
                    else f"Montando jugada {idx + 1} de {total_clips}"
                )
                progress(idx / (total_clips + 1), label)
            part = tmp / f"seg_{idx:03d}.mp4"
            if use_trail or clip_bt is not None:
                _render_clip_with_overlay(
                    exe,
                    source,
                    clip,
                    part,
                    width=width,
                    height=height,
                    has_audio=has_audio,
                    vertical=vertical,
                    fg_w=fg_w,
                    fg_h=fg_h,
                    vert_bug_y=vert_bug_y,
                    margin=margin,
                    ov=overlays.get(clip.rally_index) if overlays else None,
                    draw_trail=use_trail,
                    bullet_plan=clip_bt,
                    bug_rgba_for=bug_rgba_for,
                    badge_3d_rgba=badge_3d_rgba,
                    tmp_dir=tmp,
                    deadline=deadline,
                    check_cancelled=check_cancelled,
                )
                part_paths.append(part)
                continue

            cmd = [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{clip.start:.3f}",
                "-t",
                f"{clip.end - clip.start:.3f}",
                "-i",
                str(source),
            ]
            has_bug = clip.pre is not None and clip.post is not None
            base_in = "[base]" if vertical else "[0:v]"
            overlay_pos = f"x=(W-w)/2:y={vert_bug_y}" if vertical else f"x={margin}:y=H-h-{margin}"

            if has_bug:
                assert clip.pre is not None and clip.post is not None
                pre_png = png_for(clip.pre)
                if clip.pre == clip.post:
                    fc = f"{vert_prefix};" if vertical else ""
                    fc += f"{base_in}[1:v]overlay={overlay_pos}[v]"
                    cmd += ["-i", str(pre_png), "-filter_complex", fc, "-map", "[v]"]
                else:
                    post_png = png_for(clip.post)
                    t_chg = f"{clip.change_at:.3f}"
                    fc = f"{vert_prefix};" if vertical else ""
                    fc += (
                        f"{base_in}[1:v]overlay={overlay_pos}:enable='lt(t,{t_chg})'[v1];"
                        f"[v1][2:v]overlay={overlay_pos}:enable='gte(t,{t_chg})'[v]"
                    )
                    cmd += [
                        "-i",
                        str(pre_png),
                        "-i",
                        str(post_png),
                        "-filter_complex",
                        fc,
                        "-map",
                        "[v]",
                    ]
            elif vertical:
                cmd += ["-filter_complex", vert_prefix, "-map", "[base]"]
            else:
                cmd += ["-map", "0:v:0"]

            if has_audio:
                cmd += [
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "128k",
                ]
            else:
                cmd += ["-an"]

            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
                "-movflags",
                "+faststart",
                str(part),
            ]
            _run_ffmpeg(cmd, timeout_sec=remaining)
            part_paths.append(part)

        if check_cancelled:
            check_cancelled()
        if progress:
            progress(total_clips / (total_clips + 1), "Uniendo vídeo final")

        final_tmp = tmp / "export.mp4"
        if len(part_paths) == 1:
            part_paths[0].replace(final_tmp)
        else:
            list_file = tmp / "list.txt"
            list_file.write_text(
                "\n".join(f"file '{p.name}'" for p in part_paths) + "\n",
                encoding="utf-8",
            )
            remaining = deadline - time.monotonic()
            if remaining <= 1.0:
                raise RuntimeError("No se pudo generar el vídeo")
            _run_ffmpeg(
                [
                    exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_file),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(final_tmp),
                ],
                timeout_sec=min(90.0, remaining),
            )
        final_tmp.replace(dest)

    return dict(
        clips=len(clips),
        duration_sec=round(total_sec, 1),
        scored=any(c.pre is not None for c in clips),
        vertical=vertical,
        trail=use_trail,
        has_3d=bullet_plan is not None,
        size_bytes=dest.stat().st_size,
    )


def _select_bullet_plan(
    scenes_dir: Path | None,
    clips: list[ExportClip],
    report: dict,
    *,
    style_3d: str = "players",
    camera_3d: str = "orbit",
) -> scene3d.BulletTimePlan | None:
    if scenes_dir is None or not scenes_dir.is_dir():
        return None
    try:
        shots_by_rally: dict[int, list[dict]] = {}
        for s in report.get("shots") or ():
            if "rally" in s:
                shots_by_rally.setdefault(int(s["rally"]), []).append(s)
        clip_bounds = {c.rally_index: (c.start, c.end) for c in clips}
        return scene3d.pick_bullet_time_plan(
            scenes_dir,
            [c.rally_index for c in clips],
            clip_bounds,
            shots_by_rally,
            style=style_3d,
            camera_mode=camera_3d,
        )
    except Exception:  # noqa: BLE001
        logger.warning("Could not build 3D Bullet-Time plan from %s", scenes_dir, exc_info=True)
        return None


def build_match_video(
    source: Path,
    report: dict,
    dest: Path,
    *,
    player_name: str = "Tú",
    rival_name: str = "Rival",
    show_score: bool = True,
    show_trail: bool = False,
    show_3d: bool = False,
    style_3d: str = "players",
    camera_3d: str = "orbit",
    overlays: dict[int, overlay.RallyOverlay] | None = None,
    scenes_dir: Path | None = None,
    progress: Callable[[float, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    timeout_sec: float = 600.0,
    tmp_root: Path | None = None,
) -> dict:
    """Cut all real points of a match and composite a live TV scorebug into a shareable MP4."""
    width, height, duration, has_audio = _probe_video(source)
    clips = timeline_of(report, duration, show_score=show_score)
    bullet_plan = (
        _select_bullet_plan(
            scenes_dir, clips, report, style_3d=style_3d, camera_3d=camera_3d
        )
        if show_3d
        else None
    )
    return _render_clips(
        source,
        clips,
        dest,
        width=width,
        height=height,
        has_audio=has_audio,
        player_name=player_name,
        rival_name=rival_name,
        vertical=False,
        show_trail=show_trail,
        overlays=overlays,
        bullet_plan=bullet_plan,
        progress=progress,
        check_cancelled=check_cancelled,
        timeout_sec=timeout_sec,
        tmp_root=tmp_root,
    )


def build_highlights_video(
    source: Path,
    report: dict,
    dest: Path,
    *,
    top_n: int = 8,
    only_won: bool = True,
    player_name: str = "Tú",
    rival_name: str = "Rival",
    show_score: bool = True,
    vertical: bool = False,
    show_trail: bool = False,
    show_3d: bool = False,
    style_3d: str = "players",
    camera_3d: str = "orbit",
    overlays: dict[int, overlay.RallyOverlay] | None = None,
    scenes_dir: Path | None = None,
    progress: Callable[[float, str], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
    timeout_sec: float = 300.0,
    tmp_root: Path | None = None,
) -> dict:
    """Build a short highlight reel of the best rallies (best-first hook) in 16:9 or 9:16."""
    width, height, duration, has_audio = _probe_video(source)
    all_clips = timeline_of(report, duration, show_score=show_score)
    by_idx = {c.rally_index: c for c in all_clips}
    ranked = rank_best_rallies(report, top_n=top_n, only_won=only_won, duration=duration)
    chosen = [by_idx[item["rally"]] for item in ranked if item["rally"] in by_idx]
    if not chosen:
        raise ValueError("No hay jugadas válidas para exportar")
    bullet_plan = (
        _select_bullet_plan(
            scenes_dir, chosen, report, style_3d=style_3d, camera_3d=camera_3d
        )
        if show_3d
        else None
    )
    return _render_clips(
        source,
        chosen,
        dest,
        width=width,
        height=height,
        has_audio=has_audio,
        player_name=player_name,
        rival_name=rival_name,
        vertical=vertical,
        show_trail=show_trail,
        overlays=overlays,
        bullet_plan=bullet_plan,
        progress=progress,
        check_cancelled=check_cancelled,
        timeout_sec=timeout_sec,
        tmp_root=tmp_root,
    )


def export_filename(match_name: str) -> str:
    stem = safe_filename(match_name).removesuffix(".mp4")
    return f"{stem}-partido.mp4"


def highlights_filename(match_name: str, vertical: bool = False) -> str:
    stem = safe_filename(match_name).removesuffix(".mp4")
    suffix = "reel" if vertical else "mejores-jugadas"
    return f"{stem}-{suffix}.mp4"


def is_vertical_mp4(path: Path) -> bool:
    """Inspect MP4 stream header to tell whether a saved highlight reel is portrait (9:16)."""
    try:
        width, height, _, _ = _probe_video(path)
        return height > width
    except Exception:  # noqa: BLE001
        return False


def rally_3d_filename(match_name: str, rally_index: int, *, vertical: bool = False) -> str:
    stem = safe_filename(match_name).removesuffix(".mp4")
    return f"{stem}-jugada-{rally_index + 1}-3d{'-reel' if vertical else ''}.mp4"


def build_3d_rally_video(
    source: Path,
    scenes_dir: Path,
    rally_index: int,
    dest: Path,
    *,
    vertical: bool = False,
    camera_mode: str = "cinematic",
    show_speed: bool = True,
    slow_mo: bool = False,
    include_players: bool = False,
    check_cancelled: Callable[[], None] | None = None,
    timeout_sec: float = 120.0,
    tmp_root: Path | None = None,
) -> dict:
    """Encode the synthetic rally once, then optionally mux the original sound."""
    scene = scene3d.load_scene(scenes_dir, rally_index)
    if scene is None:
        raise ValueError("Esa jugada no está en 3D")
    start = float(scene["start"])
    duration = float(scene["end"]) - start
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Duración de jugada inválida")
    deadline = time.monotonic() + timeout_sec

    def remaining():
        if check_cancelled:
            check_cancelled()
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("Tiempo de exportación agotado")
        return seconds

    remaining()
    bodies = scene3d.load_bodies(scenes_dir) if include_players else None
    w, h = (1080, 1920) if vertical else (1920, 1080)
    rate = 0.55 if slow_mo else 1.0
    out_dur = duration / rate
    frame = None
    has_audio = False
    with (
        contextlib.suppress(av.FFmpegError, OSError, StopIteration, IndexError),
        av.open(str(source)) as video,
    ):
        has_audio = bool(video.streams.audio)
        video.seek(int(start * av.time_base))
        decoded = next(f for f in video.decode(video=0) if f.time is None or f.time >= start)
        frame = decoded.to_ndarray(format="bgr24")
    backdrop = (
        scene3d.make_video_backdrop(frame, w, h)
        if frame is not None
        else scene3d.make_studio_backdrop(w, h)
    )

    exe = ffmpeg_exe()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if tmp_root:
        tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root or dest.parent) as folder:
        silent = Path(folder) / "silent.mp4"
        cmd = [
            exe,
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(silent),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for i in range(math.ceil(out_dur * 30)):
                    remaining()
                    t = start + i * rate / 30
                    pose = scene3d.full_rally_camera_pose(
                        scene, t, camera_mode=camera_mode, aspect=w / h
                    )
                    pixels = scene3d.render_3d_frame(
                        scene, bodies, t, *pose, w, h, backdrop, show_speed=show_speed
                    )
                    proc.stdin.write(memoryview(pixels).cast("B"))
                proc.stdin.close()
                if proc.wait(timeout=remaining()):
                    raise RuntimeError("No se pudo generar el vídeo")
            finally:
                if proc.poll() is None:
                    proc.kill()

        result = silent
        if has_audio:
            muxed = Path(folder) / "audio.mp4"
            cmd = [
                exe,
                "-v",
                "error",
                "-i",
                str(silent),
                "-ss",
                str(start),
                "-t",
                str(duration),
                "-i",
                str(source),
                "-map",
                "0:v",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                *(["-filter:a", "atempo=0.55"] if slow_mo else []),
                "-movflags",
                "+faststart",
                str(muxed),
            ]
            timeout = remaining()
            with contextlib.suppress(RuntimeError, subprocess.TimeoutExpired):
                _run_ffmpeg(cmd, timeout)
                result = muxed
        remaining()
        # Stage on the destination filesystem even if tmp_root is another mount.
        if result.stat().st_dev != dest.parent.stat().st_dev:
            import shutil

            with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
                local = Path(staging) / result.name
                shutil.copyfile(result, local)
                local.replace(dest)
        else:
            result.replace(dest)
    return dict(
        rally=rally_index,
        duration_sec=round(out_dur, 1),
        vertical=vertical,
        camera_mode=camera_mode,
        show_speed=show_speed,
        slow_mo=slow_mo,
        include_players=include_players,
        size_bytes=dest.stat().st_size,
    )
