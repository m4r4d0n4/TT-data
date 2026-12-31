"""Professional 2-page A4 PDF match report generator (pure Pillow, zero extra deps).

Designed for club & league players to share directly via WhatsApp / email with their coach
or teammates: crisp broadcast header, KPI strip, prioritized focus areas, serve/receive/3rd-ball
tactics, full-court shot & miss maps, and weekly practice takeaways.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tt_data.pipeline import report as report_mod
from tt_data.pipeline.calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM
from tt_data.pipeline.reel import safe_filename

# A4 at 150 DPI -> razor-sharp print & mobile zoom, lightweight (~200-400 KB for 2 pages).
PAGE_W = 1240
PAGE_H = 1754
MARGIN = 64

# Brand & semantic palette (RGB) matching TT-data's web UI.
BG = (248, 250, 252)
WHITE = (255, 255, 255)
HEADER_BG = (15, 23, 42)
HEADER_SUB = (30, 41, 59)
INK = (15, 23, 42)
MUTED = (100, 116, 139)
BORDER = (226, 232, 240)
EMERALD = (20, 128, 106)
EMERALD_LT = (225, 245, 239)
CORAL = (220, 90, 50)
CORAL_LT = (253, 237, 232)
AMBER = (217, 119, 6)
AMBER_LT = (254, 243, 199)
BLUE_COURT = (37, 79, 168)
BLUE_COURT_DARK = (26, 56, 126)

_HEAT_RAMP = (
    ((241, 245, 249), (100, 116, 139)),
    ((251, 227, 220), (20, 24, 28)),
    ((245, 189, 169), (20, 24, 28)),
    ((232, 141, 112), (20, 24, 28)),
    ((197, 80, 47), (255, 255, 255)),
    ((138, 44, 20), (255, 255, 255)),
)

_BOLD_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)
_REG_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)

_DATE_RE = re.compile(r"\s*[\(\[]?\b\d{4}[-/.]\d{2}[-/.]\d{2}\b[\)\]]?\s*")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _BOLD_FONTS if bold else _REG_FONTS:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_w: int,
    max_lines: int = 3,
) -> list[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    remaining = words[len(" ".join(lines).split()) :] if lines else words
    if lines:
        last = " ".join(remaining)
        while draw.textlength(last, font=font) > max_w and len(last) > 4:
            last = last[:-2].rstrip() + "…"
        lines.append(last)
    else:
        while draw.textlength(cur, font=font) > max_w and len(cur) > 4:
            cur = cur[:-2].rstrip() + "…"
        lines.append(cur)
    return lines[:max_lines]


def _pct(a: int, b: int) -> str:
    return f"{round(100 * a / b)}%" if b > 0 else "—"


def _clean_title(name: str, anonymize: bool, lang: str) -> str:
    if anonymize:
        return "Partido analizado" if lang == "es" else "Analyzed match"
    clean = " ".join((name or "").split())
    return clean or ("Partido" if lang == "es" else "Match")


def _strip_date(name: str) -> str:
    return _DATE_RE.sub(" ", name).strip()


def _focus_text(item: dict, lang: str) -> tuple[str, str, str]:
    """Return ``(headline, detail, tip)`` in ES or EN for a ``report['focus']`` item."""
    fid = item.get("id", "")
    losses = int(item.get("losses") or 0)
    n = int(item.get("n") or 0)
    won = int(item.get("won") or 0)
    meta = item.get("meta") or {}
    es = lang == "es"

    rows_es = {"short": "corta", "mid": "media", "long": "larga"}
    rows_en = {"short": "short", "mid": "mid-depth", "long": "deep"}
    cols_es = {"left": "a la izquierda", "center": "al centro", "right": "a la derecha"}
    cols_en = {"left": "to the left", "center": "to the middle", "right": "to the right"}

    table_es: dict[str, tuple[str, str, str]] = {
        "serve_long": (
            "Tu saque largo te cuesta puntos",
            f"Pierdes {losses} de {n} puntos cuando sacas largo.",
            "Alterna más saque corto o varía la colocación y el efecto del largo.",
        ),
        "serve_short": (
            "Tu saque corto deja bola cómoda",
            f"Pierdes {losses} de {n} puntos tras sacar corto.",
            "Busca un segundo bote más bajo y pegado a la red, o sorprende en largo.",
        ),
        "serve_faults": (
            "Regalas puntos con faltas de saque",
            f"Fallaste {losses} de {n} saques directamente.",
            "Asegura el contacto en los saques clave antes de buscar más efecto.",
        ),
        "serve_overall": (
            "Con tu saque no llevas la iniciativa",
            f"Ganas {won} de {n} puntos cuando sacas tú.",
            "Prepara un saque con intención para atacar o controlar la 3.ª bola.",
        ),
        "receive_direct_errors": (
            "Fallos directos al restar",
            f"Fallaste {losses} de {n} restos sin meter la bola.",
            "Lee antes el efecto de la pala rival y prioriza meter el resto seguro.",
        ),
        "receive_err_vs_short": (
            "Te cuesta restar el saque corto",
            f"Fallaste {losses} de {n} restos contra saque corto.",
            "Entra más rápido bajo la mesa para cortar bajo o flipar con control.",
        ),
        "receive_err_vs_long": (
            "Te cuesta restar el saque largo",
            f"Fallaste {losses} de {n} restos contra saque largo.",
            "Guarda medio paso atrás en espera y asegura un resto profundo o topspin suave.",
        ),
        "receive_vs_short": (
            "El saque corto rival te deja en desventaja",
            f"Pierdes {losses} de {n} puntos cuando el rival saca corto.",
            "Alterna dejada corta y empuje profundo al codo para frenar su 3.ª bola.",
        ),
        "receive_vs_long": (
            "El saque largo rival te hace daño",
            f"Pierdes {losses} de {n} puntos cuando el rival saca largo.",
            "Anticipa el saque rápido y devuélvelo con colocación o iniciativa.",
        ),
        "receive_err_vs_back": (
            "Fallos al restar saques cortados",
            f"Fallaste {losses} de {n} restos contra saque cortado.",
            "Abre ligeramente el ángulo de la pala y acompaña hacia delante al cortar.",
        ),
        "receive_err_vs_top": (
            "Fallos al restar saques liftados",
            f"Fallaste {losses} de {n} restos contra saque liftado.",
            "Cierra el ángulo de la pala y bloquea o contrataca por encima de la bola.",
        ),
        "receive_return_long": (
            "Tus restos largos le dejan ataque fácil",
            f"Pierdes {losses} de {n} puntos cuando tu resto cae largo.",
            "Mete el resto largo más bajo y a las esquinas, o alterna dejadas cortas.",
        ),
        "receive_return_short": (
            "Tus restos cortos se quedan altos",
            f"Pierdes {losses} de {n} puntos cuando intentas restar corto.",
            "Amortigua la bola cerca del bote para que no suba sobre la red.",
        ),
        "receive_overall": (
            "Al resto cedes demasiados puntos",
            f"Ganas {won} de {n} puntos cuando saca el rival.",
            "Asegura el primer toque y neutraliza la 3.ª bola del rival.",
        ),
        "third_errors": (
            "Fallas demasiadas terceras bolas",
            f"Fallaste {losses} de {n} terceras bolas tras tu saque.",
            "Ajusta los pies tras sacar y busca más margen antes de acelerar.",
        ),
        "third_forehand_errors": (
            "Fallos en 3.ª bola de derecha",
            f"Fallaste {losses} de {n} terceras bolas de derecha.",
            "Recupérate antes tras el saque para entrar equilibrado al ataque.",
        ),
        "third_backhand_errors": (
            "Fallos en 3.ª bola de revés",
            f"Fallaste {losses} de {n} terceras bolas de revés.",
            "Prioriza colocación y giro en el primer revés antes de buscar potencia.",
        ),
        "long_rallies": (
            "En peloteos largos se te escapan puntos",
            f"Pierdes {losses} de {n} puntos de 5 golpes o más.",
            "Mantén regularidad al centro-revés y espera una bola cómoda para cerrar.",
        ),
        "net_misses": (
            "La mayoría de tus fallos van a la red",
            f"{losses} de {n} fallos se quedaron en la red.",
            "Levanta un poco más la bola ante efecto cortado y acompaña hacia arriba.",
        ),
        "out_misses": (
            "La mayoría de tus fallos se van fuera",
            f"{losses} de {n} fallos salieron largos o anchos.",
            "Cierra ligeramente la pala y busca más rotación para que baje antes.",
        ),
        "stroke_forehand": (
            "Muchos fallos con la derecha",
            f"Fallaste {losses} de {n} derechas en el partido.",
            "Busca más margen en el primer ataque de derecha antes de apretar.",
        ),
        "stroke_backhand": (
            "Muchos fallos con el revés",
            f"Fallaste {losses} de {n} reveses en el partido.",
            "Compacta el gesto de revés y asegura la trayectoria sobre la mesa.",
        ),
    }
    table_en: dict[str, tuple[str, str, str]] = {
        "serve_long": (
            "Your long serve is costing points",
            f"You lost {losses} of {n} points when serving long.",
            "Mix in more short serves or vary placement and spin on long serves.",
        ),
        "serve_short": (
            "Your short serve leaves easy balls",
            f"You lost {losses} of {n} points after serving short.",
            "Keep the second bounce lower and tighter to the net, or surprise long.",
        ),
        "serve_faults": (
            "Free points lost on serve faults",
            f"You missed {losses} of {n} serves directly.",
            "Prioritize clean contact on key serves before adding extra spin.",
        ),
        "serve_overall": (
            "Struggling to hold initiative on serve",
            f"You won {won} of {n} points on your serve.",
            "Pair your serve with a clear plan for the 3rd ball.",
        ),
        "receive_direct_errors": (
            "Direct errors on receive",
            f"You missed {losses} of {n} returns without landing the ball.",
            "Read the server's racket angle earlier and secure the first touch.",
        ),
        "receive_err_vs_short": (
            "Trouble returning short serves",
            f"You missed {losses} of {n} receives against short serves.",
            "Step in faster under the table to push low or flick with control.",
        ),
        "receive_err_vs_long": (
            "Trouble returning long serves",
            f"You missed {losses} of {n} receives against long serves.",
            "Hold half a step deeper in ready position and return deep with safety.",
        ),
        "receive_vs_short": (
            "Short serves put you on the back foot",
            f"You lost {losses} of {n} points against short serves.",
            "Mix tight short pushes and deep pushes to the elbow to blunt their 3rd ball.",
        ),
        "receive_vs_long": (
            "Long serves are hurting you",
            f"You lost {losses} of {n} points against long serves.",
            "Anticipate fast serves and counter with placement or early topspin.",
        ),
        "receive_err_vs_back": (
            "Errors returning backspin serves",
            f"You missed {losses} of {n} receives against backspin serves.",
            "Open the racket angle slightly and brush forward through the ball.",
        ),
        "receive_err_vs_top": (
            "Errors returning topspin serves",
            f"You missed {losses} of {n} receives against topspin serves.",
            "Close the racket angle and block or counter over the top of the ball.",
        ),
        "receive_return_long": (
            "Long returns invite easy attacks",
            f"You lost {losses} of {n} points when returning long.",
            "Keep long returns lower to the corners, or mix in short touch returns.",
        ),
        "receive_return_short": (
            "Short returns are popping up high",
            f"You lost {losses} of {n} points when returning short.",
            "Cushion the ball right off the bounce so it stays low over the net.",
        ),
        "receive_overall": (
            "Giving away too many points on receive",
            f"You won {won} of {n} points on the opponent's serve.",
            "Focus on clean first contact to neutralize their 3rd-ball attack.",
        ),
        "third_errors": (
            "Too many 3rd-ball errors",
            f"You missed {losses} of {n} 3rd balls after your serve.",
            "Recover your feet right after serving and add spin margin.",
        ),
        "third_forehand_errors": (
            "Forehand 3rd-ball misses",
            f"You missed {losses} of {n} forehand 3rd balls.",
            "Set your stance earlier after serving to attack balanced.",
        ),
        "third_backhand_errors": (
            "Backhand 3rd-ball misses",
            f"You missed {losses} of {n} backhand 3rd balls.",
            "Prioritize placement and spin on the opening backhand over raw pace.",
        ),
        "long_rallies": (
            "Losing ground in long rallies",
            f"You lost {losses} of {n} rallies of 5+ shots.",
            "Stay steady to middle/backhand and wait for a comfortable finisher.",
        ),
        "net_misses": (
            "Most misses hit the net",
            f"{losses} of {n} errors caught the net.",
            "Lift the ball more against backspin and finish upward.",
        ),
        "out_misses": (
            "Most misses go long or wide",
            f"{losses} of {n} errors sailed off the table.",
            "Close the racket slightly and brush for more topspin dip.",
        ),
        "stroke_forehand": (
            "High error rate on forehand",
            f"You missed {losses} of {n} forehands.",
            "Add safety margin on your opening forehand before accelerating.",
        ),
        "stroke_backhand": (
            "High error rate on backhand",
            f"You missed {losses} of {n} backhands.",
            "Keep the backhand stroke compact and direct over the table.",
        ),
    }

    if fid == "ball_zone":
        if es:
            r = rows_es.get(meta.get("row", "long"), "larga")
            c = cols_es.get(meta.get("col", "center"), "al centro")
            return (
                f"Te cuesta la bola {r} {c}",
                f"Fallas {losses} de {n} bolas del rival en esa zona.",
                "Entrena desplazamientos y ajuste de pala hacia esa zona en multibolas.",
            )
        r = rows_en.get(meta.get("row", "long"), "deep")
        c = cols_en.get(meta.get("col", "center"), "to the middle")
        return (
            f"Struggling with {r} balls {c}",
            f"You missed {losses} of {n} opponent balls in that zone.",
            "Drill footwork and racket adjustment into that target zone.",
        )

    mapping = table_es if es else table_en
    if fid in mapping:
        return mapping[fid]
    if es:
        return (
            "Punto a mejorar",
            f"{losses} de {n} puntos perdidos.",
            "Revisa este patrón en tus sesiones de entrenamiento.",
        )
    return (
        "Focus area",
        f"{losses} of {n} points lost.",
        "Work on this pattern during your next practice sessions.",
    )


def _strength_text(item: dict, lang: str) -> tuple[str, str]:
    fid = item.get("id", "")
    won = int(item.get("won") or 0)
    n = int(item.get("n") or 0)
    es = lang == "es"
    labels = {
        "serve_short": ("Tu saque corto funciona muy bien", "Your short serve is working great"),
        "serve_long": ("Tu saque largo hace daño", "Your long serve creates pressure"),
        "serve_overall": ("Dominas con tu saque", "Strong hold on your serve"),
        "receive_overall": ("Mandando al resto", "Strong on receive"),
        "long_rallies": ("Sólido en peloteos largos", "Solid in long rallies"),
        "stroke_forehand": ("Derecha muy fiable", "Reliable forehand"),
        "stroke_backhand": ("Revés muy fiable", "Reliable backhand"),
    }
    title = labels.get(fid, ("Punto fuerte del partido", "Key match strength"))[0 if es else 1]
    detail = f"{won} de {n} ({_pct(won, n)})" if es else f"{won} of {n} ({_pct(won, n)})"
    return title, detail


def _draw_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] = WHITE,
    outline: tuple[int, int, int] = BORDER,
    radius: int = 16,
    accent_left: tuple[int, int, int] | None = None,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=2)
    if accent_left is not None:
        x0, y0, _, y1 = box
        draw.rounded_rectangle((x0 + 2, y0 + 10, x0 + 9, y1 - 10), radius=4, fill=accent_left)


def _draw_duel_bar(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    label: str,
    won: int,
    lost: int,
    f_lbl: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    f_sub: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    lang: str,
) -> int:
    total = won + lost
    draw.text((x, y), label, fill=INK, font=f_lbl)
    right_txt = (
        f"{won}/{total} ({_pct(won, total)})"
        if total > 0
        else ("sin datos" if lang == "es" else "no data")
    )
    tw = draw.textlength(right_txt, font=f_sub)
    draw.text((x + w - tw, y + 2), right_txt, fill=MUTED, font=f_sub)

    bar_y = y + 30
    bar_h = 12
    draw.rounded_rectangle((x, bar_y, x + w, bar_y + bar_h), radius=6, fill=(232, 238, 245))
    if total > 0:
        w_won = int(round(w * won / total))
        if w_won > 0:
            draw.rounded_rectangle(
                (x, bar_y, x + max(8, w_won), bar_y + bar_h), radius=6, fill=EMERALD
            )
        if lost > 0:
            x_lost = x + w_won + (2 if w_won > 0 else 0)
            if x_lost < x + w - 4:
                draw.rounded_rectangle((x_lost, bar_y, x + w, bar_y + bar_h), radius=6, fill=CORAL)
    return y + 58


def _draw_footer(draw: ImageDraw.ImageDraw, page_num: int, total_pages: int, lang: str) -> None:
    f_foot = _font(18)
    left = (
        "Generado localmente con TT-data · Análisis de tenis de mesa"
        if lang == "es"
        else "Generated locally with TT-data · Table tennis match analysis"
    )
    right = f"{page_num} / {total_pages}"
    draw.line((MARGIN, PAGE_H - 64, PAGE_W - MARGIN, PAGE_H - 64), fill=BORDER, width=1)
    draw.text((MARGIN, PAGE_H - 46), left, fill=MUTED, font=f_foot)
    rw = draw.textlength(right, font=f_foot)
    draw.text((PAGE_W - MARGIN - rw, PAGE_H - 46), right, fill=MUTED, font=f_foot)


def _render_page_1(
    rep: dict,
    *,
    title: str,
    player_name: str,
    rival_name: str,
    lang: str,
    total_pages: int,
) -> Image.Image:
    es = lang == "es"
    img = Image.new("RGB", (PAGE_W, PAGE_H), BG)
    draw = ImageDraw.Draw(img)

    # 1. Broadcast header band
    hdr_h = 235
    draw.rectangle((0, 0, PAGE_W, hdr_h), fill=HEADER_BG)
    draw.rectangle((0, hdr_h - 6, PAGE_W, hdr_h), fill=EMERALD)

    f_brand = _font(22, bold=True)
    f_title = _font(36, bold=True)
    f_sub = _font(20)
    f_score_big = _font(48, bold=True)
    f_name = _font(24, bold=True)
    f_pill = _font(19, bold=True)

    tag = "TT-data · INFORME DE PARTIDO" if es else "TT-data · MATCH REPORT"
    draw.text((MARGIN, 34), tag, fill=(97, 223, 189), font=f_brand)

    title_lines = _wrap(draw, title, f_title, 670, max_lines=2)
    ty = 74
    for line in title_lines:
        draw.text((MARGIN, ty), line, fill=WHITE, font=f_title)
        ty += 44

    # Scoreboard card on right side of header
    stats = report_mod.match_summary(rep)
    games = rep.get("games") or stats.get("games") or []
    sets_me = sum(1 for a, b in games if a > b)
    sets_rv = sum(1 for a, b in games if b > a)

    sb_x0, sb_y0, sb_x1, sb_y1 = PAGE_W - MARGIN - 420, 32, PAGE_W - MARGIN, hdr_h - 28
    draw.rounded_rectangle((sb_x0, sb_y0, sb_x1, sb_y1), radius=14, fill=HEADER_SUB)
    # Player names & set score
    p_short = player_name[:14] + ("…" if len(player_name) > 14 else "")
    r_short = rival_name[:14] + ("…" if len(rival_name) > 14 else "")
    draw.rounded_rectangle((sb_x0 + 18, sb_y0 + 22, sb_x0 + 24, sb_y0 + 52), radius=3, fill=EMERALD)
    draw.text((sb_x0 + 34, sb_y0 + 22), p_short, fill=WHITE, font=f_name)
    draw.rounded_rectangle((sb_x0 + 18, sb_y0 + 66, sb_x0 + 24, sb_y0 + 96), radius=3, fill=CORAL)
    draw.text((sb_x0 + 34, sb_y0 + 66), r_short, fill=(226, 232, 240), font=f_name)

    if games:
        score_str = f"{sets_me} – {sets_rv}"
    else:
        score_str = f"{stats['points_won']} – {stats['points_total'] - stats['points_won']}"
    sw = draw.textlength(score_str, font=f_score_big)
    draw.text((sb_x1 - 24 - sw, sb_y0 + 26), score_str, fill=WHITE, font=f_score_big)

    if games:
        px = sb_x0 + 18
        py = sb_y1 - 44
        for a, b in games[:7]:
            pill_txt = f"{a}-{b}"
            pw = int(draw.textlength(pill_txt, font=f_pill)) + 18
            pill_fill = (20, 128, 106) if a > b else (71, 85, 105)
            draw.rounded_rectangle((px, py, px + pw, py + 28), radius=8, fill=pill_fill)
            draw.text((px + 9, py + 3), pill_txt, fill=WHITE, font=f_pill)
            px += pw + 8
    else:
        sub_txt = (
            f"{stats['points_total']} puntos registrados"
            if es
            else f"{stats['points_total']} points recorded"
        )
        draw.text((sb_x0 + 20, sb_y1 - 38), sub_txt, fill=(148, 163, 184), font=f_sub)

    # 2. Four KPI cards
    y = hdr_h + 28
    kpi_w = (PAGE_W - 2 * MARGIN - 3 * 18) // 4
    kpi_h = 122
    avg_hits = stats.get("avg_hits")
    kpis = [
        (
            "Puntos ganados" if es else "Points won",
            _pct(stats["points_won"], stats["points_total"]),
            f"{stats['points_won']} / {stats['points_total']}",
            EMERALD,
        ),
        (
            "Con tu saque" if es else "On your serve",
            _pct(stats["serve_won"], stats["serve_total"]),
            f"{stats['serve_won']} / {stats['serve_total']}",
            EMERALD,
        ),
        (
            "Al resto" if es else "On receive",
            _pct(stats["return_won"], stats["return_total"]),
            f"{stats['return_won']} / {stats['return_total']}",
            CORAL
            if stats["return_total"] and stats["return_won"] / stats["return_total"] < 0.45
            else EMERALD,
        ),
        (
            "Golpes / punto" if es else "Shots / rally",
            f"{avg_hits:.1f}" if avg_hits is not None else "—",
            f"{len([r for r in rep.get('rallies') or [] if r.get('winner') != 'none'])} "
            + ("jugadas" if es else "rallies"),
            INK,
        ),
    ]
    f_klbl = _font(18, bold=True)
    f_kval = _font(36, bold=True)
    f_ksub = _font(18)
    for i, (kl, kv, ks, col) in enumerate(kpis):
        kx = MARGIN + i * (kpi_w + 18)
        _draw_card(draw, (kx, y, kx + kpi_w, y + kpi_h), radius=14)
        draw.text((kx + 18, y + 16), kl, fill=MUTED, font=f_klbl)
        draw.text((kx + 18, y + 46), kv, fill=col, font=f_kval)
        draw.text((kx + 18, y + 92), ks, fill=MUTED, font=f_ksub)

    y += kpi_h + 32

    # 3. «Qué mejorar primero» (Focus priorities + Strength)
    f_sec = _font(26, bold=True)
    f_h3 = _font(22, bold=True)
    f_body = _font(19)
    f_tip = _font(18)
    f_badge = _font(15, bold=True)

    sec_focus = "Qué mejorar primero" if es else "What to work on first"
    draw.text((MARGIN, y), sec_focus, fill=INK, font=f_sec)
    y += 40

    focus_items = list(rep.get("focus") or [])[:3]
    if focus_items:
        for idx, item in enumerate(focus_items):
            hl, det, tip = _focus_text(item, lang)
            card_h = 122
            _draw_card(
                draw,
                (MARGIN, y, PAGE_W - MARGIN, y + card_h),
                accent_left=CORAL if idx == 0 else AMBER,
            )
            # Number badge + headline
            num_txt = f"#{idx + 1}"
            draw.rounded_rectangle(
                (MARGIN + 22, y + 16, MARGIN + 60, y + 44),
                radius=8,
                fill=CORAL_LT if idx == 0 else AMBER_LT,
            )
            draw.text(
                (MARGIN + 30, y + 20),
                num_txt,
                fill=CORAL if idx == 0 else AMBER,
                font=f_badge,
            )
            draw.text((MARGIN + 72, y + 16), hl, fill=INK, font=f_h3)

            # Confidence pill on right
            conf = item.get("confidence")
            conf_txt = (
                ("Prioridad alta" if conf == "high" else "Indicio")
                if es
                else ("High priority" if conf == "high" else "Signal")
            )
            cw = int(draw.textlength(conf_txt, font=f_badge)) + 20
            cx0 = PAGE_W - MARGIN - 18 - cw
            draw.rounded_rectangle(
                (cx0, y + 16, cx0 + cw, y + 42),
                radius=10,
                fill=CORAL_LT if conf == "high" else (241, 245, 249),
            )
            draw.text(
                (cx0 + 10, y + 20),
                conf_txt,
                fill=CORAL if conf == "high" else MUTED,
                font=f_badge,
            )

            draw.text((MARGIN + 24, y + 52), det, fill=INK, font=f_body)
            tip_lines = _wrap(draw, tip, f_tip, PAGE_W - 2 * MARGIN - 48, max_lines=2)
            draw.text(
                (MARGIN + 24, y + 80), tip_lines[0] if tip_lines else "", fill=MUTED, font=f_tip
            )
            y += card_h + 14
    else:
        status = rep.get("focus_status")
        msg = (
            (
                "Sin un patrón dominante de fallos: partido equilibrado."
                if status == "balanced"
                else "Faltan puntos con ganador marcado para detectar prioridades."
            )
            if es
            else (
                "No single error pattern dominated — balanced match."
                if status == "balanced"
                else "Mark point winners to surface prioritized takeaways."
            )
        )
        _draw_card(draw, (MARGIN, y, PAGE_W - MARGIN, y + 78), accent_left=EMERALD)
        draw.text((MARGIN + 24, y + 26), msg, fill=MUTED, font=f_body)
        y += 92

    strength = rep.get("strength")
    if strength:
        st_hl, st_det = _strength_text(strength, lang)
        _draw_card(
            draw,
            (MARGIN, y, PAGE_W - MARGIN, y + 66),
            fill=EMERALD_LT,
            outline=(167, 224, 208),
            accent_left=EMERALD,
        )
        prefix = "Lo que te funciona: " if es else "What's working: "
        draw.text((MARGIN + 24, y + 20), f"{prefix}{st_hl} — {st_det}", fill=EMERALD, font=f_h3)
        y += 84
    else:
        y += 10

    # 4. «Saque, resto y 3.ª bola»
    opening = rep.get("opening") or {}
    if opening and y < PAGE_H - 420:
        draw.text(
            (MARGIN, y),
            "Saque, resto y 3.ª bola" if es else "Serve, receive & 3rd ball",
            fill=INK,
            font=f_sec,
        )
        y += 40
        srv = opening.get("serve") or {}
        rcv = opening.get("receive") or {}
        thd = opening.get("third") or {}

        srv_depth = srv.get("by_depth") or {}
        rcv_depth = rcv.get("vs_depth") or {}
        thd_kind = thd.get("by_kind") or {}
        rcv_err_n = int((rcv.get("direct_errors") or {}).get("n") or 0)

        col_w = (PAGE_W - 2 * MARGIN - 2 * 18) // 3
        box_h = 166
        blocks = [
            (
                "Tu saque" if es else "Your serve",
                srv,
                int(srv.get("won") or 0),
                [
                    ("Corto" if es else "Short", srv_depth.get("short") or {}),
                    ("Largo" if es else "Long", srv_depth.get("long") or {}),
                ],
                EMERALD,
            ),
            (
                "Tu resto" if es else "Your receive",
                rcv,
                rcv_err_n,
                [
                    ("Vs corto" if es else "Vs short", rcv_depth.get("short") or {}),
                    ("Vs largo" if es else "Vs long", rcv_depth.get("long") or {}),
                ],
                CORAL,
            ),
            (
                "Tu 3.ª bola" if es else "Your 3rd ball",
                thd,
                int(thd.get("errors") or 0),
                [
                    ("Derecha" if es else "Forehand", thd_kind.get("forehand") or {}),
                    ("Revés" if es else "Backhand", thd_kind.get("backhand") or {}),
                ],
                EMERALD,
            ),
        ]
        for bi, (btitle, ov_b, main_num, subs, accent) in enumerate(blocks):
            bx = MARGIN + bi * (col_w + 18)
            _draw_card(draw, (bx, y, bx + col_w, y + box_h), radius=14)
            draw.text((bx + 18, y + 14), btitle, fill=MUTED, font=f_klbl)
            bn = int(ov_b.get("n") or 0)
            if bi == 0:
                main_val = f"{main_num}/{bn} ({_pct(main_num, bn)})" if bn else "—"
            else:
                main_val = (
                    (f"{main_num} fallos / {bn}" if es else f"{main_num} errors / {bn}")
                    if bn
                    else "—"
                )
            draw.text(
                (bx + 18, y + 44), main_val, fill=accent if bn else MUTED, font=_font(24, bold=True)
            )
            sy = y + 86
            for slbl, sb in subs:
                sn = int(sb.get("n") or 0)
                sw_v = int(sb.get("won") or 0)
                se_v = int(sb.get("errors") or 0)
                if sn:
                    sval = (
                        f"{sw_v}/{sn} ({_pct(sw_v, sn)})"
                        if bi == 0
                        else f"{se_v} err · {sw_v}/{sn}"
                    )
                else:
                    sval = "—"
                draw.text((bx + 18, sy), slbl, fill=INK, font=f_tip)
                tw = draw.textlength(sval, font=f_tip)
                draw.text((bx + col_w - 18 - tw, sy), sval, fill=MUTED, font=f_tip)
                sy += 30
        y += box_h + 28

    # 5. «Qué entrenar esta semana» action box at bottom of page 1
    if focus_items and y < PAGE_H - 180:
        box_h = min(145, PAGE_H - 86 - y)
        if box_h >= 100:
            _draw_card(
                draw,
                (MARGIN, y, PAGE_W - MARGIN, y + box_h),
                fill=(240, 249, 255),
                outline=(186, 230, 253),
                accent_left=(2, 132, 199),
            )
            hdr = (
                "Sugerencia para tu próximo entrenamiento"
                if es
                else "Suggested focus for your next practice"
            )
            draw.text((MARGIN + 24, y + 16), hdr, fill=(3, 105, 161), font=f_h3)
            top_hl, _, top_tip = _focus_text(focus_items[0], lang)
            line1 = f"• {top_hl}: {top_tip}"
            wrapped = _wrap(draw, line1, f_tip, PAGE_W - 2 * MARGIN - 48, max_lines=2)
            ly = y + 52
            for ln in wrapped:
                draw.text((MARGIN + 24, ly), ln, fill=INK, font=f_tip)
                ly += 28

    _draw_footer(draw, 1, total_pages, lang)
    return img


def _draw_2d_shot_court(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    shots: list[dict],
    lang: str,
) -> None:
    """Draw a clean 2D ITTF court (you at bottom) plotting your shots: in, net & out."""
    es = lang == "es"
    pad_x, pad_y = 62, 54
    tw = w - 2 * pad_x
    th = h - 2 * pad_y
    cx0, cy0 = x0 + pad_x, y0 + pad_y
    cx1, cy1 = cx0 + tw, cy0 + th
    net_y = cy0 + th // 2

    # Outer out-of-bounds apron
    draw.rounded_rectangle(
        (x0, y0, x0 + w, y0 + h), radius=14, fill=(241, 245, 249), outline=BORDER, width=2
    )
    # Blue ITTF table surface
    draw.rectangle((cx0, cy0, cx1, cy1), fill=BLUE_COURT)
    draw.rectangle((cx0, cy0, cx1, cy1), outline=WHITE, width=3)
    draw.line((cx0 + tw // 2, cy0, cx0 + tw // 2, cy1), fill=(220, 232, 250), width=2)
    # Net line extending past sidelines
    draw.line((cx0 - 16, net_y, cx1 + 16, net_y), fill=(15, 23, 42), width=4)
    draw.line((cx0 - 16, net_y - 2, cx1 + 16, net_y - 2), fill=WHITE, width=2)

    f_lbl = _font(15, bold=True)
    top_l = "Fondo del rival" if es else "Opponent end"
    bot_l = "Tu lado" if es else "Your end"
    draw.text(
        (cx0 + tw // 2 - draw.textlength(top_l, font=f_lbl) / 2, y0 + 14),
        top_l,
        fill=MUTED,
        font=f_lbl,
    )
    draw.text(
        (cx0 + tw // 2 - draw.textlength(bot_l, font=f_lbl) / 2, cy1 + 14),
        bot_l,
        fill=MUTED,
        font=f_lbl,
    )

    half_len = TABLE_LENGTH_CM * 0.5  # 137 cm
    mine = [s for s in shots if s.get("mine") and s.get("ends")]

    def map_pt(spot: list[float], is_net: bool = False) -> tuple[int, int]:
        sx, sy = float(spot[0]), float(spot[1])
        u = sx / TABLE_WIDTH_CM
        px = int(round(cx0 + max(-0.14, min(1.14, u)) * tw))
        px = max(x0 + 16, min(x0 + w - 16, px))
        if is_net:
            return px, net_y
        v = sy / half_len  # 0 at net -> 1 at rival baseline
        py = int(round(net_y - max(-0.08, min(1.14, v)) * (th * 0.5)))
        py = max(y0 + 38, min(y0 + h - 18, py))
        return px, py

    for s in mine:
        ends = s.get("ends")
        if ends == "in" and s.get("land"):
            px, py = map_pt(s["land"])
            r = 6
            if s.get("guess"):
                draw.ellipse((px - r, py - r, px + r, py + r), outline=(110, 231, 183), width=2)
            else:
                draw.ellipse(
                    (px - r, py - r, px + r, py + r),
                    fill=(52, 211, 153),
                    outline=WHITE,
                    width=1,
                )
        elif ends == "net" and s.get("miss"):
            px, py = map_pt(s["miss"], is_net=True)
            d = 6
            draw.line((px - d, py - d, px + d, py + d), fill=(251, 146, 60), width=3)
            draw.line((px - d, py + d, px + d, py - d), fill=(251, 146, 60), width=3)
        elif ends == "out" and s.get("miss"):
            px, py = map_pt(s["miss"])
            d = 6
            draw.line((px - d, py - d, px + d, py + d), fill=CORAL, width=3)
            draw.line((px - d, py + d, px + d, py - d), fill=CORAL, width=3)


def _draw_miss_heatmap_court(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    shots: list[dict],
    lang: str,
) -> None:
    """Draw a 3x3 miss-rate heatmap on your half of the table for incoming opponent balls."""
    es = lang == "es"
    draw.rounded_rectangle(
        (x0, y0, x0 + w, y0 + h), radius=14, fill=(241, 245, 249), outline=BORDER, width=2
    )
    pad_x, pad_y = 40, 56
    gw = w - 2 * pad_x
    gh = h - 2 * pad_y
    gx0, gy0 = x0 + pad_x, y0 + pad_y

    f_lbl = _font(15, bold=True)
    f_cell = _font(22, bold=True)
    f_sub = _font(15)
    net_lbl = "Red" if es else "Net"
    end_lbl = "Tu fondo (vista desde tu lado)" if es else "Your baseline (your view)"
    draw.text(
        (gx0 + gw // 2 - draw.textlength(net_lbl, font=f_lbl) / 2, y0 + 16),
        net_lbl,
        fill=MUTED,
        font=f_lbl,
    )
    draw.line((gx0 - 12, gy0 - 8, gx0 + gw + 12, gy0 - 8), fill=INK, width=3)
    draw.text(
        (gx0 + gw // 2 - draw.textlength(end_lbl, font=f_lbl) / 2, gy0 + gh + 16),
        end_lbl,
        fill=MUTED,
        font=f_lbl,
    )

    # Aggregate incoming opponent balls by (row 0=short..2=long, col 0=left..2=right from YOUR view)
    tot = [[0] * 3 for _ in range(3)]
    miss = [[0] * 3 for _ in range(3)]
    half_len = TABLE_LENGTH_CM * 0.5
    for i, s in enumerate(shots):
        if s.get("mine") or not s.get("land"):
            continue
        lx, ly = float(s["land"][0]), float(s["land"][1])
        # Opponent's left is your right -> mirror X
        c = min(2, max(0, int((TABLE_WIDTH_CM - lx) / (TABLE_WIDTH_CM / 3.0))))
        r = min(2, max(0, int(ly / (half_len / 3.0))))
        tot[r][c] += 1
        # Check if next shot in same rally was mine and missed (or rally ended with no return)
        nxt = (
            shots[i + 1]
            if i + 1 < len(shots) and shots[i + 1].get("rally") == s.get("rally")
            else None
        )
        if nxt is None or (nxt.get("mine") and nxt.get("ends") in ("net", "out")):
            miss[r][c] += 1

    cell_w = (gw - 12) // 3
    cell_h = (gh - 12) // 3
    max_rate = max(
        (miss[r][c] / tot[r][c] for r in range(3) for c in range(3) if tot[r][c] >= 2),
        default=0.5,
    )
    for r in range(3):
        for c in range(3):
            cx = gx0 + c * (cell_w + 6)
            cy = gy0 + r * (cell_h + 6)
            t_n, m_n = tot[r][c], miss[r][c]
            if t_n == 0:
                fill, ink = _HEAT_RAMP[0]
            else:
                rate = m_n / t_n
                step = min(
                    len(_HEAT_RAMP) - 1, 1 + int(rate / max(0.25, max_rate) * (len(_HEAT_RAMP) - 2))
                )
                fill, ink = _HEAT_RAMP[step]
            draw.rounded_rectangle((cx, cy, cx + cell_w, cy + cell_h), radius=10, fill=fill)
            main_t = _pct(m_n, t_n) if t_n >= 2 else (f"{m_n}/{t_n}" if t_n else "—")
            mw = draw.textlength(main_t, font=f_cell)
            draw.text(
                (cx + (cell_w - mw) / 2, cy + cell_h // 2 - 20), main_t, fill=ink, font=f_cell
            )
            if t_n:
                sub_t = f"{m_n}/{t_n}"
                sw = draw.textlength(sub_t, font=f_sub)
                draw.text(
                    (cx + (cell_w - sw) / 2, cy + cell_h // 2 + 12), sub_t, fill=ink, font=f_sub
                )


def _render_page_2(
    rep: dict,
    *,
    title: str,
    lang: str,
    total_pages: int,
) -> Image.Image:
    es = lang == "es"
    img = Image.new("RGB", (PAGE_W, PAGE_H), BG)
    draw = ImageDraw.Draw(img)

    # Compact page 2 header
    draw.rectangle((0, 0, PAGE_W, 92), fill=HEADER_BG)
    draw.rectangle((0, 88, PAGE_W, 92), fill=EMERALD)
    hdr_t = (
        f"TT-data · MAPA Y DESGLOSE TÉCNICO — {title[:42]}"
        if es
        else f"TT-data · COURT MAP & TECHNICAL BREAKDOWN — {title[:42]}"
    )
    draw.text((MARGIN, 30), hdr_t, fill=WHITE, font=_font(22, bold=True))

    y = 122
    f_sec = _font(24, bold=True)
    f_lbl = _font(19, bold=True)
    f_sub = _font(18)

    shots = list(rep.get("shots") or [])
    court_w = (PAGE_W - 2 * MARGIN - 28) // 2
    court_h = 460

    draw.text(
        (MARGIN, y), "Dónde van tus bolas" if es else "Where your balls go", fill=INK, font=f_sec
    )
    draw.text(
        (MARGIN + court_w + 28, y),
        "Bolas del rival que fallas" if es else "Incoming balls you miss",
        fill=INK,
        font=f_sec,
    )
    y += 38

    _draw_2d_shot_court(draw, MARGIN, y, court_w, court_h, shots, lang)
    _draw_miss_heatmap_court(draw, MARGIN + court_w + 28, y, court_w, court_h, shots, lang)

    y += court_h + 16
    # Compact legend under courts
    mine_shots = [s for s in shots if s.get("mine") and s.get("ends")]
    n_in = sum(1 for s in mine_shots if s.get("ends") == "in")
    n_net = sum(1 for s in mine_shots if s.get("ends") == "net")
    n_out = sum(1 for s in mine_shots if s.get("ends") == "out")
    leg_l = (
        f"Dentro: {n_in} ({_pct(n_in, len(mine_shots))})   ·   Red: {n_net}   ·   Fuera: {n_out}"
        if es
        else f"In: {n_in} ({_pct(n_in, len(mine_shots))})   ·   Net: {n_net}   ·   Out: {n_out}"
    )
    leg_r = (
        "Más oscuro = mayor tasa de fallo en esa zona"
        if es
        else "Darker = higher miss rate in that zone"
    )
    draw.text((MARGIN + 4, y), leg_l, fill=MUTED, font=f_sub)
    draw.text((MARGIN + court_w + 32, y), leg_r, fill=MUTED, font=f_sub)

    y += 50

    # Bottom half: two structured breakdown columns
    col_w = (PAGE_W - 2 * MARGIN - 28) // 2
    col_l_x = MARGIN
    col_r_x = MARGIN + col_w + 28

    # Left card: Rally phases + per-set breakdown
    rallies = [r for r in (rep.get("rallies") or []) if r.get("winner") in ("me", "rival")]
    phase_defs = (
        ("Saque y resto (1–2 golpes)" if es else "Serve & receive (1–2 shots)", "start"),
        ("3.º y 4.º golpe" if es else "3rd & 4th ball", "early"),
        ("Peloteo largo (5+ golpes)" if es else "Long rallies (5+ shots)", "long"),
    )
    sets_list = sorted({int(r["set"]) for r in rallies if r.get("set") is not None})
    left_h = 260 + min(5, len(sets_list)) * 58 + (40 if sets_list else 0)
    left_h = min(left_h, PAGE_H - 96 - y)
    _draw_card(draw, (col_l_x, y, col_l_x + col_w, y + left_h))
    ly = y + 22
    draw.text(
        (col_l_x + 22, ly),
        "Por duración del punto" if es else "By rally length",
        fill=INK,
        font=f_sec,
    )
    ly += 42
    for plbl, pkey in phase_defs:
        sub = [r for r in rallies if r.get("phase") == pkey]
        won = sum(1 for r in sub if r.get("winner") == "me")
        lost = sum(1 for r in sub if r.get("winner") == "rival")
        ly = _draw_duel_bar(draw, col_l_x + 22, ly, col_w - 44, plbl, won, lost, f_lbl, f_sub, lang)

    if sets_list and ly + 90 < y + left_h:
        ly += 12
        draw.text((col_l_x + 22, ly), "Por set" if es else "By game", fill=INK, font=f_sec)
        ly += 38
        for snum in sets_list[:5]:
            if ly + 56 > y + left_h:
                break
            sub = [r for r in rallies if r.get("set") == snum]
            won = sum(1 for r in sub if r.get("winner") == "me")
            lost = sum(1 for r in sub if r.get("winner") == "rival")
            slbl = f"Set {snum}" if es else f"Game {snum}"
            ly = _draw_duel_bar(
                draw, col_l_x + 22, ly, col_w - 44, slbl, won, lost, f_lbl, f_sub, lang
            )

    # Right card: Stroke accuracy + Spin performance
    _draw_card(draw, (col_r_x, y, col_r_x + col_w, y + left_h))
    ry = y + 22
    draw.text(
        (col_r_x + 22, ry),
        "Fiabilidad por golpe" if es else "Accuracy by stroke",
        fill=INK,
        font=f_sec,
    )
    ry += 42
    stroke_defs = (
        ("Derecha" if es else "Forehand", "forehand"),
        ("Revés" if es else "Backhand", "backhand"),
        ("Saque" if es else "Serve", "serve"),
    )
    for slbl, skey in stroke_defs:
        sub = [s for s in mine_shots if s.get("kind") == skey]
        s_in = sum(1 for s in sub if s.get("ends") == "in")
        s_bad = len(sub) - s_in
        ry = _draw_duel_bar(
            draw, col_r_x + 22, ry, col_w - 44, slbl, s_in, s_bad, f_lbl, f_sub, lang
        )

    # Incoming opponent spin breakdown (returned vs missed)
    rec_spin: dict[str, list[int]] = {"top": [0, 0], "back": [0, 0]}
    for i, s in enumerate(shots):
        if s.get("mine") or s.get("spin") not in rec_spin:
            continue
        sp = s["spin"]
        nxt = (
            shots[i + 1]
            if i + 1 < len(shots) and shots[i + 1].get("rally") == s.get("rally")
            else None
        )
        missed = nxt is None or (nxt.get("mine") and nxt.get("ends") in ("net", "out"))
        rec_spin[sp][1 if missed else 0] += 1

    if (sum(rec_spin["top"]) + sum(rec_spin["back"])) > 0 and ry + 150 < y + left_h:
        ry += 12
        draw.text(
            (col_r_x + 22, ry),
            "Respuesta ante efecto rival" if es else "Return vs opponent spin",
            fill=INK,
            font=f_sec,
        )
        ry += 38
        for splbl, spkey in (
            ("Contra bola liftada" if es else "Vs topspin", "top"),
            ("Contra bola cortada" if es else "Vs backspin", "back"),
        ):
            ok_n, bad_n = rec_spin[spkey]
            ry = _draw_duel_bar(
                draw, col_r_x + 22, ry, col_w - 44, splbl, ok_n, bad_n, f_lbl, f_sub, lang
            )

    _draw_footer(draw, 2, total_pages, lang)
    return img


def build_match_pdf(
    rep: dict,
    *,
    match_name: str = "Partido",
    player_name: str = "Tú",
    rival_name: str = "Rival",
    anonymize: bool = False,
    lang: str = "es",
) -> bytes:
    """Render a crisp 2-page A4 match report PDF in memory and return raw PDF bytes."""
    norm_lang = "en" if str(lang).lower().startswith("en") else "es"
    if anonymize:
        p_name = "Jugador A" if norm_lang == "es" else "Player A"
        r_name = "Jugador B" if norm_lang == "es" else "Player B"
        title = _clean_title("", True, norm_lang)
    else:
        p_name = " ".join((player_name or "").split()) or ("Tú" if norm_lang == "es" else "You")
        r_name = " ".join((rival_name or "").split()) or (
            "Rival" if norm_lang == "es" else "Opponent"
        )
        title = _clean_title(match_name, False, norm_lang)

    has_page_2 = bool(rep.get("shots") or rep.get("rallies"))
    total_pages = 2 if has_page_2 else 1

    pages = [
        _render_page_1(
            rep,
            title=title,
            player_name=p_name,
            rival_name=r_name,
            lang=norm_lang,
            total_pages=total_pages,
        )
    ]
    if has_page_2:
        pages.append(_render_page_2(rep, title=title, lang=norm_lang, total_pages=total_pages))

    buf = io.BytesIO()
    pages[0].save(
        buf,
        format="PDF",
        resolution=150.0,
        save_all=True,
        append_images=pages[1:],
        title=title if not anonymize else "TT-data Report",
        author="TT-data",
    )
    return buf.getvalue()


def pdf_filename(match_name: str, anonymize: bool = False) -> str:
    if anonymize:
        return "informe-partido.pdf"
    stem = safe_filename(_strip_date(match_name) or match_name).removesuffix(".mp4")
    return f"{stem}-informe.pdf"
