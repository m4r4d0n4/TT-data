"""Offline instant demo match generator.

Creates a complete, realistic 3-set club match ("Demo · Liga Club", 2–1: 11–8, 8–11, 11–7)
with a playable H.264 + AAC MP4 video, calibrated virtual camera, 3D ball-only scenes,
strokes, spin labels, scoreboard timeline, and tactical insights — all in ~4 seconds on CPU
with zero internet access, GPU, or ML weights required.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import subprocess
import tempfile
import uuid
import wave
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from tt_data.models import CalibrationConfig, MatchSegment, Point2D
from tt_data.pipeline import (
    analysis,
    codec,
    flight,
    ingest,
    report,
    scene3d,
    scenes,
    space,
    spin,
    story,
)
from tt_data.pipeline.calibration import (
    NET_HEIGHT_CM,
    TABLE_CORNERS_CM,
    TABLE_LENGTH_CM,
    TABLE_WIDTH_CM,
)

if TYPE_CHECKING:
    from tt_data.storage import Store

logger = logging.getLogger(__name__)

DEMO_MATCH_ID = "demo-match"
DEMO_SOURCE_ID = "demo-source"
DEMO_MATCH_NAME = "Demo · Liga Club"

_WIDTH = 640
_HEIGHT = 360
_FPS = 15.0
_NET_Y = TABLE_LENGTH_CM / 2.0
_SET_BREAK_SEC = 44.0  # > scoring.BREAK (40 s) so set_numbers detects each game change.
_RALLY_GAP_SEC = 0.45
_AUDIO_SR = 24000


def _build_camera(width: int = _WIDTH, height: int = _HEIGHT) -> space.Camera:
    """Create a realistic 3/4-elevated club broadcast camera looking at the table centre."""
    pos = np.array([96.0, 545.0, 178.0], dtype=float)
    target = np.array([TABLE_WIDTH_CM / 2.0, TABLE_LENGTH_CM / 2.0, 4.0], dtype=float)
    forward = target - pos
    forward /= np.linalg.norm(forward)
    # World is left-handed (x left->right from near end, y far->near, z up).
    right = np.cross(np.array([0.0, 0.0, 1.0]), forward)
    right /= np.linalg.norm(right)
    # Image +y points downward (-z, +y_near), matching scene3d._project_points exactly.
    down = np.cross(right, forward)
    down /= np.linalg.norm(down)
    rotation = np.vstack([right, down, forward])
    translation = -rotation @ pos
    focal = 1.06 * width
    centre = np.array([width / 2.0, height / 2.0], dtype=float)
    return space.Camera(rotation, translation, focal, centre, 0.0, 0.0)


def _norm_points(camera: space.Camera, world_pts: np.ndarray) -> list[Point2D]:
    px = camera.project(world_pts)
    return [
        Point2D(
            x=round(float(np.clip(x / _WIDTH, 0.0, 1.0)), 4),
            y=round(float(np.clip(y / _HEIGHT, 0.0, 1.0)), 4),
        )
        for x, y in px
    ]


def _world_spot(across: float, away_from_net: float, target_side: str) -> tuple[float, float]:
    """Convert shooter-relative (across 0..152.5, away 0..137) into world (x, y) on target_side."""
    if target_side == "far":
        # Hitter is on near end: x goes left->right, y decreases from NET_Y toward 0.
        return float(across), float(_NET_Y - away_from_net)
    # Hitter is on far end: mirror x, y increases from NET_Y toward TABLE_LENGTH_CM.
    return float(TABLE_WIDTH_CM - across), float(_NET_Y + away_from_net)


def _other(side: str) -> str:
    return "far" if side == "near" else "near"


def _hitter_xy(
    target_x: float, hitter_side: str, depth_behind: float = 28.0
) -> tuple[float, float]:
    y = TABLE_LENGTH_CM + depth_behind if hitter_side == "near" else -depth_behind
    x = float(np.clip(target_x, 8.0, TABLE_WIDTH_CM - 8.0))
    return x, y


def _hand_kind(x_rel: float, rng: random.Random, preferred: str | None = None) -> str:
    if preferred in ("forehand", "backhand"):
        return preferred
    # Right-handed default: right half tends to be forehand, left half backhand.
    if x_rel >= TABLE_WIDTH_CM * 0.52:
        return "forehand" if rng.random() < 0.85 else "backhand"
    return "backhand" if rng.random() < 0.82 else "forehand"


def _spin_push(spin_name: str | None) -> list[float]:
    if spin_name == "top":
        return [0.0, 0.0, -210.0]
    if spin_name == "back":
        return [0.0, 0.0, 155.0]
    return [0.0, 0.0, 0.0]


def _make_rally_spec(
    rally_idx: int,
    set_idx: int,
    me_side: str,
    me_serves: bool,
    me_wins: bool,
    t0: float,
    rng: random.Random,
    archetype: str,
) -> dict:
    """Build one physically consistent rally with nodes, pushes, strokes, and spins."""
    server_side = me_side if me_serves else _other(me_side)
    receiver_side = _other(server_side)
    winner_side = me_side if me_wins else _other(me_side)
    loser_side = _other(winner_side)

    nodes: list[dict] = []
    pushes: list[list[float]] = []
    strokes_out: list[dict] = []
    spins_out: list[dict] = []
    bounces_out: list[dict] = []

    def add_node(kind: str, event: str, side: str, t: float, at: list[float]) -> None:
        nodes.append(
            dict(
                kind=kind,
                event=event,
                time=round(t, 3),
                side=side,
                guessed=False,
                stand=None,
                wrist=None,
                at=[round(float(at[0]), 1), round(float(at[1]), 1), round(float(at[2]), 1)],
            )
        )

    # --- Serve -------------------------------------------------------------------------
    srv_long = archetype in (
        "my_srv_long_lost",
        "rival_srv_long_err",
        "rival_srv_long_push_lost",
        "rival_srv_long_won",
    )
    srv_spin = "top" if archetype == "my_srv_long_lost" else "back"
    if archetype in ("rival_srv_short_won", "rival_srv_short_lost") and rng.random() < 0.45:
        srv_spin = "top"

    srv_across = (
        rng.uniform(18.0, 56.0)
        if archetype in ("rival_srv_long_err", "rival_srv_long_push_lost")
        else rng.uniform(22.0, 132.0)
    )
    srv_away = rng.uniform(102.0, 126.0) if srv_long else rng.uniform(44.0, 74.0)
    srv_land_x, srv_land_y = _world_spot(srv_across, srv_away, receiver_side)
    own_away = rng.uniform(86.0, 114.0)
    own_x, own_y = _world_spot(
        float(np.clip(srv_across + rng.uniform(-14, 14), 16, TABLE_WIDTH_CM - 16)),
        own_away,
        server_side,
    )
    hit0_x, hit0_y = _hitter_xy(own_x, server_side, depth_behind=rng.uniform(14.0, 26.0))
    t_serve = t0 + 0.35
    add_node("hit", "serve", server_side, t_serve, [hit0_x, hit0_y, rng.uniform(20.0, 28.0)])
    strokes_out.append(
        dict(
            time=round(t_serve, 3),
            rally=rally_idx,
            mine=server_side == me_side,
            kind="serve",
            sure=True,
            side=server_side,
            seen=True,
            head=None,
        )
    )
    spins_out.append(
        dict(
            rally=rally_idx,
            time=round(t_serve, 3),
            side=server_side,
            mine=server_side == me_side,
            spin=srv_spin,
        )
    )

    t_own = t_serve + 0.21
    pushes.append([0.0, 0.0, 0.0])
    add_node("bounce", "own", server_side, t_own, [own_x, own_y, flight.RADIUS])
    bounces_out.append(dict(time=round(t_own, 3), x=round(own_x, 1), y=round(own_y, 1)))

    t_srv_land = t_own + (0.39 if srv_long else 0.45)
    pushes.append(_spin_push(srv_spin))
    add_node("bounce", "bounce", receiver_side, t_srv_land, [srv_land_x, srv_land_y, flight.RADIUS])
    bounces_out.append(
        dict(time=round(t_srv_land, 3), x=round(srv_land_x, 1), y=round(srv_land_y, 1))
    )

    # Decide exact sequence of post-serve strokes.
    # Each step: (spin_name, ends, target_across, target_away, dt, preferred_hand)
    # ends in ("in", "net", "out")
    plan_steps: list[tuple[str, str, float, float, float, str | None]] = []

    if archetype == "my_srv_short_ace":
        # Direct ace: rival misses receive into net.
        plan_steps = [("back", "net", rng.uniform(40, 110), 0.0, 0.24, "backhand")]
    elif archetype == "my_srv_short_3rd_won":
        # Rival pushes long backspin -> user lifts 3rd ball FH topspin winner (or 5-shot win).
        n_extra = 0 if rng.random() < 0.6 else 2
        plan_steps = [
            ("back", "in", rng.uniform(86, 134), rng.uniform(96, 124), 0.46, "backhand"),
            ("top", "in", rng.uniform(22, 132), rng.uniform(98, 128), 0.20, "forehand"),
        ]
        if n_extra == 0:
            plan_steps.append(("top", "out", rng.uniform(30, 125), 145.0, 0.32, "backhand"))
        else:
            plan_steps.extend(
                [
                    ("top", "in", rng.uniform(30, 125), rng.uniform(88, 120), 0.27, "backhand"),
                    ("top", "in", rng.uniform(18, 136), rng.uniform(102, 130), 0.18, "forehand"),
                    ("top", "net", rng.uniform(35, 115), 0.0, 0.22, "forehand"),
                ]
            )
    elif archetype == "my_srv_short_lost":
        # Rival pushes backspin, user pushes back into net or loses rally.
        plan_steps = [
            ("back", "in", rng.uniform(20, 66), rng.uniform(86, 122), 0.48, "backhand"),
            ("back", "net", rng.uniform(40, 110), 0.0, 0.24, "backhand"),
        ]
    elif archetype == "my_srv_long_lost":
        # Rival attacks user's long serve aggressively; user blocks wide on FH.
        plan_steps = [
            ("top", "in", rng.uniform(92, 136), rng.uniform(102, 130), 0.21, "forehand"),
            ("top", "out", rng.uniform(30, 120), 148.0, 0.32, "forehand"),
        ]
    elif archetype == "my_srv_long_won":
        # User wins a fast counter-topspin exchange after long serve!
        plan_steps = [
            ("top", "in", rng.uniform(85, 132), rng.uniform(98, 124), 0.22, "forehand"),
            ("top", "in", rng.uniform(20, 65), rng.uniform(104, 128), 0.19, "forehand"),
            ("top", "in", rng.uniform(90, 135), rng.uniform(96, 124), 0.22, "backhand"),
            ("top", "in", rng.uniform(18, 58), rng.uniform(108, 130), 0.17, "forehand"),
            ("top", "out", rng.uniform(40, 115), 146.0, 0.30, "backhand"),
        ]
    elif archetype == "rival_srv_long_err":
        # User misses receive directly vs rival's long backspin serve!
        plan_steps = [("back", "net", rng.uniform(30, 95), 0.0, 0.24, "backhand")]
    elif archetype == "rival_srv_long_push_lost":
        # User pushes rival's long backspin serve passively -> rival attacks 3rd ball and wins.
        plan_steps = [
            ("back", "in", rng.uniform(45, 115), rng.uniform(94, 122), 0.48, "backhand"),
            ("top", "in", rng.uniform(90, 136), rng.uniform(102, 128), 0.20, "forehand"),
            ("top", "in", rng.uniform(40, 115), rng.uniform(86, 118), 0.28, "forehand"),
            ("top", "in", rng.uniform(94, 138), rng.uniform(106, 130), 0.18, "forehand"),
            ("top", "out", rng.uniform(35, 120), 146.0, 0.31, "forehand"),
        ]
    elif archetype == "rival_srv_long_won":
        # User opens with topspin on rival's long backspin serve and wins!
        plan_steps = [
            ("top", "in", rng.uniform(22, 130), rng.uniform(98, 126), 0.22, "forehand"),
            ("top", "in", rng.uniform(75, 130), rng.uniform(88, 118), 0.27, "backhand"),
            ("top", "in", rng.uniform(18, 60), rng.uniform(105, 130), 0.18, "forehand"),
            ("top", "net", rng.uniform(35, 115), 0.0, 0.22, "backhand"),
        ]
    elif archetype == "rival_srv_short_won":
        # Short push battle then user opens backspin and wins.
        plan_steps = [
            ("back", "in", rng.uniform(30, 115), rng.uniform(48, 82), 0.48, "forehand"),
            ("back", "in", rng.uniform(76, 132), rng.uniform(94, 124), 0.46, "backhand"),
            ("top", "in", rng.uniform(20, 62), rng.uniform(100, 128), 0.22, "forehand"),
            ("top", "in", rng.uniform(82, 132), rng.uniform(88, 118), 0.26, "backhand"),
            ("top", "in", rng.uniform(22, 128), rng.uniform(106, 130), 0.17, "forehand"),
            ("top", "out", rng.uniform(45, 110), 147.0, 0.31, "forehand"),
        ]
    elif archetype == "rival_srv_short_lost":
        # Push-push rally where user keeps pushing and eventually nets or gets attacked.
        if rng.random() < 0.55:
            plan_steps = [
                ("back", "in", rng.uniform(30, 115), rng.uniform(55, 88), 0.48, "forehand"),
                ("back", "in", rng.uniform(82, 132), rng.uniform(96, 124), 0.47, "backhand"),
                ("back", "in", rng.uniform(45, 110), rng.uniform(88, 118), 0.48, "forehand"),
                ("top", "in", rng.uniform(86, 134), rng.uniform(102, 128), 0.21, "forehand"),
                ("top", "net", rng.uniform(35, 115), 0.0, 0.23, "forehand"),
            ]
        else:
            plan_steps = [
                ("back", "in", rng.uniform(35, 110), rng.uniform(52, 84), 0.47, "forehand"),
                ("back", "in", rng.uniform(82, 130), rng.uniform(92, 122), 0.48, "backhand"),
                ("back", "net", rng.uniform(40, 110), 0.0, 0.24, "forehand"),
            ]
    else:
        # Epic highlight rally (8–10 strokes, fast counter-topspin up to ~80 km/h).
        hitter = receiver_side
        steps_count = 7 if me_wins == (server_side == me_side) else 8
        final_hitter = receiver_side if (steps_count - 1) % 2 == 0 else server_side
        if final_hitter != loser_side:
            steps_count += 1
        for k in range(steps_count):
            is_last = k == steps_count - 1
            sp = "back" if k == 0 else "top"
            if is_last:
                end_kind = "out" if rng.random() < 0.6 else "net"
                plan_steps.append(
                    (
                        sp,
                        end_kind,
                        rng.uniform(30, 122),
                        146.0 if end_kind == "out" else 0.0,
                        0.30 if end_kind == "out" else 0.22,
                        "forehand",
                    )
                )
            else:
                dt = 0.46 if k == 0 else rng.uniform(0.16, 0.23)
                plan_steps.append(
                    (
                        sp,
                        "in",
                        rng.uniform(16, 136),
                        rng.uniform(96, 130),
                        dt,
                        "forehand" if k % 2 == 1 else "backhand",
                    )
                )
            hitter = _other(hitter)

    # Guarantee final hitter is loser_side so story matches scoreboard winner 100%!
    last_step_hitter = receiver_side if (len(plan_steps) - 1) % 2 == 0 else server_side
    if last_step_hitter != loser_side:
        # Append one clean winner counter + miss if parity mismatched.
        plan_steps[-1] = (
            "top",
            "in",
            rng.uniform(22, 130),
            rng.uniform(100, 128),
            0.33,
            "forehand",
        )
        plan_steps.append(("top", "out", rng.uniform(35, 120), 146.0, 0.44, "backhand"))

    # Materialise every post-serve hit and outcome node.
    cur_side = receiver_side
    cur_t = t_srv_land
    cur_x = srv_land_x

    for step_idx, (sp, ends, across, away, dt, pref_hand) in enumerate(plan_steps):
        opp_side = _other(cur_side)
        # Ball rises from bounce on cur_side to hitter's strike point.
        hit_dt = 0.16 if step_idx == 0 and not srv_long else 0.20
        hit_t = cur_t + hit_dt
        depth_back = 12.0 if (step_idx == 0 and not srv_long) else rng.uniform(18.0, 42.0)
        hx = float(np.clip(cur_x + rng.uniform(-8, 8), 8.0, TABLE_WIDTH_CM - 8.0))
        hy = TABLE_LENGTH_CM + depth_back if cur_side == "near" else -depth_back
        hz = rng.uniform(20.0, 34.0) if sp == "top" else rng.uniform(14.0, 22.0)
        pushes.append([0.0, 0.0, 0.0])
        add_node("hit", "hit", cur_side, hit_t, [hx, hy, hz])

        # Shooter-relative x for FH/BH classification.
        x_rel = hx if cur_side == "near" else TABLE_WIDTH_CM - hx
        kind = _hand_kind(x_rel, rng, pref_hand)
        strokes_out.append(
            dict(
                time=round(hit_t, 3),
                rally=rally_idx,
                mine=cur_side == me_side,
                kind=kind,
                sure=True,
                side=cur_side,
                seen=True,
                head=None,
            )
        )
        spins_out.append(
            dict(
                rally=rally_idx,
                time=round(hit_t, 3),
                side=cur_side,
                mine=cur_side == me_side,
                spin=sp,
            )
        )

        if ends == "in":
            lx, ly = _world_spot(across, away, opp_side)
            land_t = hit_t + dt
            pushes.append(_spin_push(sp))
            add_node("bounce", "bounce", opp_side, land_t, [lx, ly, flight.RADIUS])
            bounces_out.append(dict(time=round(land_t, 3), x=round(lx, 1), y=round(ly, 1)))
            cur_side = opp_side
            cur_t = land_t
            cur_x = lx
        elif ends == "net":
            net_x = float(np.clip(across, 12.0, TABLE_WIDTH_CM - 12.0))
            net_t = hit_t + dt
            pushes.append(_spin_push(sp))
            add_node("net", "net", "net", net_t, [net_x, _NET_Y, rng.uniform(6.5, 11.5)])
            fall_y = _NET_Y + (16.0 if cur_side == "near" else -16.0)
            end_t = net_t + 0.18
            pushes.append([0.0, 0.0, 0.0])
            add_node("end", "dead", cur_side, end_t, [net_x, fall_y, flight.RADIUS])
            cur_t = end_t
        else:
            # Out long past opponent's end line.
            out_x = float(np.clip(across, 14.0, TABLE_WIDTH_CM - 14.0))
            out_y = -24.0 if opp_side == "far" else TABLE_LENGTH_CM + 24.0
            end_t = hit_t + dt
            pushes.append(_spin_push(sp))
            add_node("end", "out", opp_side, end_t, [out_x, out_y, -10.0])
            cur_t = end_t

    checks = ["seen"] * (len(nodes) - 1)
    story_entry = dict(
        cost=8.0,
        nodes=nodes,
        pushes=pushes,
        checks=checks,
        seen=[round(n["time"], 3) for n in nodes],
        errors=[0.5] * len(nodes),
    )

    rally_start = round(t0, 2)
    rally_end = round(cur_t + 0.35, 2)
    return dict(
        rally_idx=rally_idx,
        set_idx=set_idx,
        me_side=me_side,
        me_wins=me_wins,
        start=rally_start,
        serve=round(t_serve, 2),
        end=rally_end,
        hits=len(strokes_out),
        loser_side=loser_side,
        story_entry=story_entry,
        strokes=strokes_out,
        spins=spins_out,
        bounces=bounces_out,
    )


def _plan_match_points() -> list[tuple[int, str, bool, bool, str]]:
    """Return 56 deterministic points across 3 sets (11–8, 8–11, 11–7) with rich tactics."""
    # Exact point winners per set:
    # Set 1 (near): 11 me, 8 rival -> 19 points
    set1_wins = [
        True,
        True,
        False,
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
        False,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
    ]
    # Set 2 (far): 8 me, 11 rival -> 19 points
    set2_wins = [
        False,
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        False,
        True,
        False,
        True,
        True,
        False,
    ]
    # Set 3 (near): 11 me, 7 rival -> 18 points
    set3_wins = [
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        True,
        False,
        True,
    ]
    sets = [
        (0, "near", set1_wins),
        (1, "far", set2_wins),
        (2, "near", set3_wins),
    ]

    # Separate archetype queues by (me_serves, me_wins) so tactical insights are crisp and balanced.
    queues: dict[tuple[bool, bool], list[str]] = {
        # User serves & wins (17 pts): mostly short serves + 3rd ball / aces + 3 epic rallies
        (True, True): [
            "my_srv_short_3rd_won",
            "my_srv_short_ace",
            "my_srv_short_3rd_won",
            "epic",
            "my_srv_short_3rd_won",
            "my_srv_long_won",
            "my_srv_short_3rd_won",
            "my_srv_short_ace",
            "my_srv_short_3rd_won",
            "epic",
            "my_srv_short_3rd_won",
            "my_srv_short_3rd_won",
            "my_srv_long_won",
            "my_srv_short_ace",
            "my_srv_short_3rd_won",
            "epic",
            "my_srv_short_3rd_won",
        ],
        # User serves & loses (12 pts): mostly long serves attacked by rival + a few short misses
        (True, False): [
            "my_srv_long_lost",
            "my_srv_long_lost",
            "my_srv_short_lost",
            "my_srv_long_lost",
            "my_srv_long_lost",
            "my_srv_short_lost",
            "my_srv_long_lost",
            "epic",
            "my_srv_long_lost",
            "my_srv_short_lost",
            "my_srv_long_lost",
            "my_srv_long_lost",
        ],
        # Rival serves & user wins (13 pts): good returns vs short serves + some openings vs long
        (False, True): [
            "rival_srv_short_won",
            "rival_srv_long_won",
            "rival_srv_short_won",
            "epic",
            "rival_srv_short_won",
            "rival_srv_short_won",
            "rival_srv_long_won",
            "rival_srv_short_won",
            "epic",
            "rival_srv_short_won",
            "rival_srv_long_won",
            "rival_srv_short_won",
            "epic",
        ],
        # Rival serves & user loses (14 pts): direct errors & passive pushes vs long backspin.
        (False, False): [
            "rival_srv_long_err",
            "rival_srv_long_push_lost",
            "rival_srv_long_err",
            "rival_srv_short_lost",
            "rival_srv_long_err",
            "rival_srv_long_push_lost",
            "rival_srv_long_err",
            "rival_srv_short_lost",
            "rival_srv_long_err",
            "rival_srv_long_push_lost",
            "rival_srv_long_err",
            "rival_srv_short_lost",
            "rival_srv_long_err",
            "rival_srv_long_push_lost",
        ],
    }
    cursors = {k: 0 for k in queues}
    out: list[tuple[int, str, bool, bool, str]] = []
    for set_idx, me_side, wins in sets:
        for n, me_wins in enumerate(wins):
            me_serves = ((set_idx + (n // 2 if n < 20 else n)) % 2) == 0
            key = (me_serves, me_wins)
            q = queues[key]
            arch = q[cursors[key] % len(q)]
            cursors[key] += 1
            out.append((set_idx, me_side, me_serves, me_wins, arch))
    return out


def _render_base_arena(camera: space.Camera) -> np.ndarray:
    """Render a crisp dark-arena ITTF blue table backdrop once for the demo MP4."""
    backdrop = scene3d.make_studio_backdrop(_WIDTH, _HEIGHT)
    cam_pos = np.array(
        [camera.position[0], camera.position[2], camera.position[1]], dtype=np.float32
    )
    fwd = camera.rotation[2]
    cam_fwd = np.array([fwd[0], fwd[2], fwd[1]], dtype=np.float32)
    fov_deg = float(np.degrees(2.0 * np.arctan(_HEIGHT / (2.0 * camera.focal))))
    empty_scene = dict(
        fps=_FPS,
        start=0.0,
        end=0.0,
        me="near",
        ball=[],
        events=[],
        flights=[],
        players={},
    )
    return scene3d.render_3d_frame(
        empty_scene,
        None,
        0.0,
        cam_pos,
        cam_fwd,
        fov_deg,
        _WIDTH,
        _HEIGHT,
        backdrop,
        show_speed=False,
    )


def _draw_scorebug(
    frame: np.ndarray,
    sets_me: int,
    sets_rival: int,
    pts_me: int,
    pts_rival: int,
    me_serves: bool,
) -> None:
    """Draw a minimal broadcast scorebug in the top-left corner of the demo video."""
    x0, y0, w, h = 16, 14, 152, 42
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0.0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + 3, y0 + h // 2), (114, 138, 15), -1)  # BGR emerald
    cv2.rectangle(frame, (x0, y0 + h // 2), (x0 + 3, y0 + h), (43, 112, 217), -1)  # BGR orange
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "DEMO", (x0 + 9, y0 + 15), font, 0.38, (238, 242, 246), 1, cv2.LINE_AA)
    cv2.putText(frame, "RIVAL", (x0 + 9, y0 + 35), font, 0.38, (200, 208, 216), 1, cv2.LINE_AA)
    dot_y = y0 + 11 if me_serves else y0 + 31
    cv2.circle(frame, (x0 + 76, dot_y), 3, (110, 232, 255), -1, cv2.LINE_AA)
    cv2.putText(
        frame, str(sets_me), (x0 + 93, y0 + 15), font, 0.40, (190, 200, 210), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, str(sets_rival), (x0 + 93, y0 + 35), font, 0.40, (190, 200, 210), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, f"{pts_me:2d}", (x0 + 118, y0 + 16), font, 0.44, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.putText(
        frame, f"{pts_rival:2d}", (x0 + 118, y0 + 36), font, 0.44, (255, 255, 255), 1, cv2.LINE_AA
    )


def _synthesize_audio(rallies: list[dict], duration: float, dest_wav: Path) -> None:
    """Create a tiny crisp PCM WAV with paddle-hit and table-bounce clicks."""
    n_samples = max(1, int(np.ceil(duration * _AUDIO_SR)))
    buf = np.zeros(n_samples, dtype=np.float32)

    t_hit = np.arange(int(0.035 * _AUDIO_SR), dtype=np.float32) / _AUDIO_SR
    hit_wave = 0.26 * np.exp(-t_hit * 130.0) * np.sin(2.0 * np.pi * 620.0 * t_hit)
    t_bnc = np.arange(int(0.028 * _AUDIO_SR), dtype=np.float32) / _AUDIO_SR
    bnc_wave = 0.22 * np.exp(-t_bnc * 165.0) * np.sin(2.0 * np.pi * 1180.0 * t_bnc)

    for r in rallies:
        for node in r["story_entry"]["nodes"]:
            idx = int(round(node["time"] * _AUDIO_SR))
            clip = (
                hit_wave
                if node["kind"] == "hit"
                else bnc_wave
                if node["kind"] == "bounce"
                else None
            )
            if clip is None or idx < 0 or idx >= n_samples:
                continue
            end = min(n_samples, idx + len(clip))
            buf[idx:end] += clip[: end - idx]

    pcm = np.clip(buf * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(dest_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_AUDIO_SR)
        wf.writeframes(pcm.tobytes())


def _render_demo_video(
    dest_mp4: Path,
    camera: space.Camera,
    rallies: list[dict],
    duration: float,
) -> None:
    """Encode a fast, clean H.264 + AAC MP4 matching the exact 3D ball physics."""
    base_arena = _render_base_arena(camera)
    total_frames = max(1, int(round(duration * _FPS)))

    # Pre-compute score state per rally.
    rally_meta = []
    sets_me = sets_rival = 0
    pts_me = pts_rival = 0
    cur_set = 0
    for r in rallies:
        if r["set_idx"] != cur_set:
            if pts_me > pts_rival:
                sets_me += 1
            else:
                sets_rival += 1
            pts_me = pts_rival = 0
            cur_set = r["set_idx"]
        story_e = r["story_entry"]
        nodes = story_e["nodes"]
        pts_arr = np.array([n["at"] for n in nodes], dtype=float)
        times_arr = np.array([n["time"] for n in nodes], dtype=float)
        pushes_arr = np.array(story_e["pushes"], dtype=float)
        me_serves = r["strokes"][0]["mine"]
        rally_meta.append(
            dict(
                start=r["start"],
                end=r["end"],
                first=float(times_arr[0]),
                last=float(times_arr[-1]),
                pts=pts_arr,
                times=times_arr,
                pushes=pushes_arr,
                bounces=[(n["time"], n["at"]) for n in nodes if n["kind"] == "bounce"],
                sets=(sets_me, sets_rival),
                score=(pts_me, pts_rival),
                me_serves=me_serves,
                me_wins=r["me_wins"],
            )
        )
        if r["me_wins"]:
            pts_me += 1
        else:
            pts_rival += 1

    exe = ingest.ffmpeg_exe()
    tmp_dir = Path(tempfile.mkdtemp(prefix="tt-demo-"))
    wav_path = tmp_dir / "audio.wav"
    tmp_mp4 = dest_mp4.with_name(f".{uuid.uuid4().hex}.mp4")
    try:
        _synthesize_audio(rallies, duration, wav_path)
        enc_args = codec.h264_encoder_args(
            crf=26, preset="ultrafast", pix_fmt="yuv420p", ffmpeg=exe
        )
        cmd = [
            exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{_WIDTH}x{_HEIGHT}",
            "-r",
            str(_FPS),
            "-i",
            "pipe:0",
            "-i",
            str(wav_path),
            *enc_args,
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(tmp_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        r_idx = 0
        cached_idle_key: tuple | None = None
        cached_idle_bytes: bytes = b""

        broken_pipe = False
        try:
            for f_idx in range(total_frames):
                t = f_idx / _FPS
                while r_idx + 1 < len(rally_meta) and t > rally_meta[r_idx]["end"] + 0.1:
                    r_idx += 1
                rm = rally_meta[r_idx]
                in_flight = rm["first"] <= t <= rm["last"]
                if not in_flight:
                    after = t > rm["last"]
                    s_me, s_rv = rm["sets"]
                    p_me, p_rv = rm["score"]
                    if after:
                        if rm["me_wins"]:
                            p_me += 1
                        else:
                            p_rv += 1
                    idle_key = (s_me, s_rv, p_me, p_rv, rm["me_serves"])
                    if idle_key != cached_idle_key:
                        idle = base_arena.copy()
                        _draw_scorebug(idle, s_me, s_rv, p_me, p_rv, rm["me_serves"])
                        cached_idle_bytes = idle.tobytes()
                        cached_idle_key = idle_key
                    proc.stdin.write(cached_idle_bytes)
                    continue

                frame = base_arena.copy()
                # Subtle recent bounce ripple
                for bt, bat in rm["bounces"]:
                    age = t - bt
                    if 0.0 <= age <= 0.42:
                        bpx = camera.project(np.array([bat]))[0]
                        rad = int(round(4 + age * 28))
                        cv2.circle(
                            frame,
                            (int(round(bpx[0])), int(round(bpx[1]))),
                            rad,
                            (235, 225, 110),
                            1,
                            cv2.LINE_AA,
                        )
                # Ball + contact shadow on table
                pos3 = flight.along(rm["pts"], rm["times"], rm["pushes"], np.array([t]))[0]
                if 0.0 <= pos3[0] <= TABLE_WIDTH_CM and 0.0 <= pos3[1] <= TABLE_LENGTH_CM:
                    sh = camera.project(np.array([[pos3[0], pos3[1], 0.2]]))[0]
                    sr = max(2, int(round(5 + max(0.0, pos3[2]) * 0.06)))
                    cv2.ellipse(
                        frame,
                        (int(round(sh[0])), int(round(sh[1]))),
                        (sr, max(2, sr // 2)),
                        0,
                        0,
                        360,
                        (26, 46, 78),
                        -1,
                        cv2.LINE_AA,
                    )
                bpx = camera.project(np.array([pos3]))[0]
                bx, by = int(round(bpx[0])), int(round(bpx[1]))
                if 0 <= bx < _WIDTH and 0 <= by < _HEIGHT:
                    cv2.circle(frame, (bx, by), 5, (190, 220, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (bx, by), 4, (255, 255, 255), -1, cv2.LINE_AA)

                _draw_scorebug(frame, *rm["sets"], *rm["score"], rm["me_serves"])
                proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            broken_pipe = True
        finally:
            with suppress(OSError):
                proc.stdin.close()
            proc.stdin = None
        try:
            _, stderr_bytes = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.wait()
            raise RuntimeError("Demo video encoding timed out") from exc
        stderr = (stderr_bytes or b"").decode("utf-8", errors="replace")
        if broken_pipe or proc.returncode != 0 or not tmp_mp4.is_file():
            raise RuntimeError(f"Demo video encoding failed ({proc.returncode}): {stderr[-300:]}")
        tmp_mp4.replace(dest_mp4)
    finally:
        tmp_mp4.unlink(missing_ok=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _atomic_json(path: Path, payload: object) -> None:
    tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _is_demo_intact(store: Store) -> MatchSegment | None:
    """Return the stored demo match if all its generated artifacts are still valid."""
    match = store.get_match(DEMO_MATCH_ID)
    if not match or match.status != "ready" or not match.calibration:
        return None
    video = store.match_video_path(DEMO_MATCH_ID)
    dest = video.with_name("analysis.json")
    if not video.is_file() or not dest.is_file():
        return None
    cfg = match.calibration
    config = (
        tuple((p.x, p.y) for p in cfg.table_corners),
        tuple((p.x, p.y) for p in cfg.scoreboard_corners or []),
        cfg.player_handedness == "right",
    )
    player = ((), cfg.player_initial_side)
    data = analysis.load(video, dest, config, player)
    if not data:
        return None
    posts = [(p.x, p.y) for p in cfg.net_posts or []]
    story_sig = story.signature(data["signature"], posts)
    if story.read(dest.parent, story_sig) is None:
        return None
    scenes_dir = dest.with_name("scenes")
    idx = scenes.read(scenes_dir, scenes.signature(story_sig))
    if not idx or not scenes.spun(idx) or not (scenes_dir / "plan.json").is_file():
        return None
    if not dest.with_name("points.json").is_file() or not dest.with_name("spins.json").is_file():
        return None
    return match


def ensure_demo_match(store: Store) -> MatchSegment:
    """Return the offline demo match, generating it cleanly if missing or outdated."""
    existing = _is_demo_intact(store)
    if existing is not None:
        return existing

    camera = _build_camera(_WIDTH, _HEIGHT)
    world_corners = np.c_[TABLE_CORNERS_CM, np.zeros(4)]
    table_corners = _norm_points(camera, world_corners)
    net_posts_world = np.array(
        [[0.0, _NET_Y, NET_HEIGHT_CM], [TABLE_WIDTH_CM, _NET_Y, NET_HEIGHT_CM]], dtype=float
    )
    net_posts = _norm_points(camera, net_posts_world)
    scoreboard_corners = [
        Point2D(x=0.025, y=0.039),
        Point2D(x=0.263, y=0.039),
        Point2D(x=0.263, y=0.156),
        Point2D(x=0.025, y=0.156),
    ]

    rng = random.Random(20260401)
    plan_points = _plan_match_points()
    rallies_built: list[dict] = []
    t_cursor = 0.6
    prev_set = 0
    for idx, (set_idx, me_side, me_serves, me_wins, arch) in enumerate(plan_points):
        if idx > 0:
            t_cursor += _SET_BREAK_SEC if set_idx != prev_set else _RALLY_GAP_SEC
        built = _make_rally_spec(idx, set_idx, me_side, me_serves, me_wins, t_cursor, rng, arch)
        rallies_built.append(built)
        t_cursor = built["end"]
        prev_set = set_idx

    duration = round(t_cursor + 1.2, 2)

    # Build match folder and render the real MP4 video first so signatures match its exact stat.
    match_dir = store.match_dir(DEMO_MATCH_ID)
    video_path = store.match_video_path(DEMO_MATCH_ID)
    _render_demo_video(video_path, camera, rallies_built, duration)

    calibration = CalibrationConfig(
        frame_time_sec=round(rallies_built[0]["serve"], 2),
        table_corners=table_corners,
        net_posts=net_posts,
        scoreboard_corners=scoreboard_corners,
        scoreboard_left_side="near",
        player_handedness="right",
        player_initial_side="near",
    )
    config = (
        tuple((p.x, p.y) for p in calibration.table_corners),
        tuple((p.x, p.y) for p in calibration.scoreboard_corners or []),
        True,
    )
    player = ((), calibration.player_initial_side)
    analysis_sig = analysis.signature(video_path, config)
    strokes_sig = analysis._strokes_signature(video_path, config, player)
    posts_xy = [(p.x, p.y) for p in calibration.net_posts or []]
    story_sig = story.signature(strokes_sig, posts_xy)
    scenes_sig = scenes.signature(story_sig)

    # Assemble analysis.json, strokes.json, points.json, story.json, spins.json, and scenes/.
    all_bounces: list[dict] = []
    all_trail: list[dict] = []
    all_strokes: list[dict] = []
    all_rallies: list[dict] = []
    all_sides: list[str] = []
    scores_timeline: list[dict] = []
    story_rallies: list[dict] = []
    scene_rallies_plan: list[dict] = []
    scene_index_rallies: list[dict] = []
    scene_spins: list[dict] = []

    cam_desc = scenes.describe_camera(camera, np.array([_WIDTH, _HEIGHT], dtype=float))
    cam_scene = {k: cam_desc[k] for k in ("position", "forward", "fov")}

    # Track board score where left == "near" side (matching scoreboard_left_side="near").
    cur_set = -1
    left_pts = right_pts = 0
    for r in rallies_built:
        if r["set_idx"] != cur_set:
            cur_set = r["set_idx"]
            left_pts = right_pts = 0
            scores_timeline.append(
                dict(
                    time=round(max(0.0, r["start"] - 0.3), 2),
                    left=0,
                    right=0,
                    kind="initial" if cur_set == 0 else "reset",
                    finished=False,
                )
            )
        left_is_me = r["me_side"] == "near"
        left_won = r["me_wins"] == left_is_me
        if left_won:
            left_pts += 1
        else:
            right_pts += 1
        is_set_done = (left_pts >= 11 or right_pts >= 11) and abs(left_pts - right_pts) >= 2
        scores_timeline.append(
            dict(
                time=round(r["end"] + 0.15, 2),
                left=left_pts,
                right=right_pts,
                kind="point",
                finished=is_set_done,
            )
        )

        all_rallies.append(
            dict(
                start=r["start"],
                serve=r["serve"],
                end=r["end"],
                hits=r["hits"],
                won="left" if left_won else "right",
            )
        )
        all_sides.append(r["me_side"])
        all_bounces.extend(r["bounces"])
        all_strokes.extend(r["strokes"])

        story_e = r["story_entry"]
        story_rallies.append({r["loser_side"]: story_e})

        # Sample dense 2D trail points along the real 3D trajectory so trail overlays work too.
        pts_arr = np.array([n["at"] for n in story_e["nodes"]], dtype=float)
        times_arr = np.array([n["time"] for n in story_e["nodes"]], dtype=float)
        pushes_arr = np.array(story_e["pushes"], dtype=float)
        sample_ts = np.arange(times_arr[0], times_arr[-1] + 1e-6, 1.0 / _FPS)
        pos3 = flight.along(pts_arr, times_arr, pushes_arr, sample_ts)
        proj = camera.project(pos3)
        for st, (px, py) in zip(sample_ts, proj, strict=True):
            if 0.0 <= px <= _WIDTH and 0.0 <= py <= _HEIGHT:
                all_trail.append(
                    dict(
                        time=round(float(st), 3),
                        x=round(float(px / _WIDTH), 4),
                        y=round(float(py / _HEIGHT), 4),
                    )
                )

        # Build ball-only 3D scene entry for plan.json & index.json.
        scene_start = round(max(0.0, float(times_arr[0]) - scenes.LEAD), 4)
        scene_end = round(min(duration, float(times_arr[-1]) + scenes.LEAD), 4)
        frames_list = list(range(int(round(scene_start * _FPS)), int(round(scene_end * _FPS)) + 1))
        if not frames_list:
            frames_list = [int(round(scene_start * _FPS))]
        plan_nodes = [
            dict(
                kind=n["kind"],
                side=n["side"],
                time=n["time"],
                at=n["at"],
                face=None,
            )
            for n in story_e["nodes"]
        ]
        made_rally = dict(
            rally=r["rally_idx"],
            quality="good",
            start=scene_start,
            end=scene_end,
            me=r["me_side"],
            nodes=plan_nodes,
            checks=story_e["checks"],
            pushes=story_e["pushes"],
            people={"near": [], "far": []},
            frames=frames_list,
        )
        made_rally["scene"] = dict(
            fps=_FPS,
            start=round(frames_list[0] / _FPS, 4),
            end=round(frames_list[-1] / _FPS, 4),
            me=r["me_side"],
            quality="good",
            ball=scenes.ball_track(made_rally, np.array(frames_list) / _FPS),
            events=[{k: n[k] for k in ("kind", "side", "time", "at")} for n in plan_nodes],
            flights=story_e["checks"],
            camera=cam_scene,
        )
        scene_rallies_plan.append(made_rally)
        scene_index_rallies.append(
            dict(
                rally=r["rally_idx"],
                quality="good",
                time=r["serve"],
                start=made_rally["scene"]["start"],
                end=made_rally["scene"]["end"],
            )
        )
        scene_spins.extend(r["spins"])

    analysis_doc = dict(
        signature=analysis_sig,
        scores_version=analysis.SCORES_VERSION,
        poses_version=analysis.POSES_VERSION,
        rallies_version=analysis.RALLIES_VERSION,
        poses=[],
        trail=all_trail,
        bounces=all_bounces,
        scores=scores_timeline,
        warnings=[],
        rallies=all_rallies,
        doubts=[],
    )
    strokes_doc = dict(
        signature=strokes_sig,
        sides=all_sides,
        strokes=all_strokes,
    )
    points_doc = dict(left="near", confirmed=True, winners=[])
    story_doc = dict(
        signature=story_sig,
        camera=story.describe_camera(camera),
        heard=True,
        rallies=story_rallies,
    )

    # Pre-seed spins.json matching whatever spin cascade mode is installed on this host.
    weights_path = spin._weights_for(match_dir)
    pose_weights = spin._pose_weights_for(match_dir)
    base_mode = "hybrid" if spin.spin_v2.has_model(weights_path) else "physics"
    spin_mode = f"{base_mode}+pose" if spin.spin_pose.has_model(pose_weights) else base_mode
    data_stub = analysis_doc | strokes_doc
    results = report.outcomes(data_stub, points_doc, story_doc)
    spins_by_rally: dict[str, dict] = {}
    for idx, r in enumerate(rallies_built):
        winner = results[idx][0]
        side = r["me_side"]
        key = [report.end_of(winner, side) if winner != "none" else None, side]
        spins_by_rally[str(idx)] = dict(key=key, strokes=r["spins"])
    spins_doc = dict(
        version=spin.STORY_VERSION,
        mode=spin_mode,
        story=story_sig,
        rallies=spins_by_rally,
    )

    # Write all artifacts cleanly.
    _atomic_json(match_dir / "analysis.json", analysis_doc)
    _atomic_json(match_dir / "strokes.json", strokes_doc)
    _atomic_json(match_dir / "points.json", points_doc)
    _atomic_json(match_dir / "story.json", story_doc)
    _atomic_json(match_dir / "spins.json", spins_doc)
    _atomic_json(
        match_dir / "table.json",
        dict(
            found=dict(
                time=calibration.frame_time_sec,
                corners=[[p.x, p.y] for p in table_corners],
                posts=[[p.x, p.y] for p in net_posts],
                confidence=1.0,
            )
        ),
    )

    scenes_dir = match_dir / "scenes"
    shutil.rmtree(scenes_dir, ignore_errors=True)
    scenes_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        scenes_dir / "plan.json",
        dict(
            video=str(video_path),
            fps=_FPS,
            width=_WIDTH,
            height=_HEIGHT,
            camera=cam_desc,
            hand="right",
            rallies=scene_rallies_plan,
        ),
    )
    _atomic_json(scenes_dir / "gaps.json", dict(rallies=[]))
    _atomic_json(
        scenes_dir / "index.json",
        dict(
            signature=scenes_sig,
            rallies=scene_index_rallies,
            gaps=[],
            spins=dict(version=spin.VERSION, strokes=scene_spins),
        ),
    )
    # Mark body tracking skipped so hosts with SMPLer-X installed never queue GPU jobs on the demo.
    for r in rallies_built:
        (scenes_dir / f"{r['rally_idx']}.skip").write_text("", encoding="utf-8")

    analysis._clear_read_cache()
    with story._story_lock:
        story._story_cache.pop(match_dir / "story.json", None)

    match = MatchSegment(
        id=DEMO_MATCH_ID,
        source_id=DEMO_SOURCE_ID,
        name=DEMO_MATCH_NAME,
        start_sec=0.0,
        end_sec=duration,
        duration_sec=duration,
        width=_WIDTH,
        height=_HEIGHT,
        fps=_FPS,
        handedness="right",
        status="ready",
        calibration=calibration,
        scenes_gaps=False,
    )
    return store.upsert_match(match)
