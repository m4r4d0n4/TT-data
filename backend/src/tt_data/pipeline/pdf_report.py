"""Professional 2-page A4 PDF match report generator (pure Pillow, zero extra deps).

Designed for club & league players to share directly via WhatsApp / email with their coach
or teammates: quiet light web-matched editorial header, open KPI strip, prioritized focus areas,
serve/receive/3rd-ball tactics, perspective court & miss maps, and weekly practice takeaways.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from tt_data.pipeline import insights
from tt_data.pipeline import report as report_mod
from tt_data.pipeline.calibration import TABLE_LENGTH_CM, TABLE_WIDTH_CM
from tt_data.pipeline.reel import safe_filename

# A4 at 150 DPI -> razor-sharp print & mobile zoom, lightweight (~200-400 KB for 2 pages).
PAGE_W = 1240
PAGE_H = 1754
MARGIN = 64

# Quiet and light palette matching frontend/src/styles.css hex-for-hex.
BG = (255, 255, 255)  # --bg: #fff
PANEL = (243, 244, 245)  # --panel-2: #f3f4f5
BORDER = (228, 231, 234)  # --border: #e4e7ea
INK = (20, 24, 28)  # --text: #14181c
MUTED = (98, 107, 117)  # --muted: #626b75
ACCENT = (11, 110, 90)  # --accent: #0b6e5a
TINT = (226, 243, 238)  # --tint: #e2f3ee
ME = (15, 138, 114)  # --me: #0f8a72
RIVAL = (217, 112, 43)  # --rival: #d9702b
MISS_RED = (192, 57, 43)  # .cross / .bad: #c0392b
FLOOR = (244, 245, 246)  # .balls .floor: #f4f5f6
SURFACE = (220, 235, 231)  # .balls .surface: #dcebe7
WHITE = (255, 255, 255)

_HEAT_RAMP = (
    ((243, 244, 245), (98, 107, 117)),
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


def _draw_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] = PANEL,
    radius: int = 12,
    accent_left: tuple[int, int, int] | None = None,
) -> None:
    """Flat, borderless quiet panel matching TT-data's ``--panel-2`` / ``.focus-lead`` style."""
    draw.rounded_rectangle(box, radius=radius, fill=fill)
    if accent_left is not None:
        x0, y0, _, y1 = box
        draw.rounded_rectangle((x0, y0 + 2, x0 + 5, y1 - 2), radius=3, fill=accent_left)


def _draw_chip(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    fill: tuple[int, int, int] = WHITE,
    outline: tuple[int, int, int] = BORDER,
    ink: tuple[int, int, int] = INK,
) -> int:
    tw = int(draw.textlength(text, font=font))
    w = tw + 22
    draw.rounded_rectangle((x, y, x + w, y + 34), radius=9, fill=fill, outline=outline, width=1)
    draw.text((x + 11, y + 7), text, fill=ink, font=font)
    return w


def _draw_brand_bar(draw: ImageDraw.ImageDraw, right_label: str) -> int:
    """Minimal white top bar identical to ``<header className='brand'>TT<span>data</span>``."""
    f_tt = _font(26, bold=True)
    f_lbl = _font(16, bold=True)
    y = 44
    draw.text((MARGIN, y), "TT", fill=INK, font=f_tt)
    tt_w = draw.textlength("TT", font=f_tt)
    draw.text((MARGIN + tt_w, y), "data", fill=ACCENT, font=f_tt)
    rw = draw.textlength(right_label, font=f_lbl)
    draw.text((PAGE_W - MARGIN - rw, y + 6), right_label, fill=MUTED, font=f_lbl)
    draw.line((MARGIN, y + 44, PAGE_W - MARGIN, y + 44), fill=BORDER, width=1)
    return y + 68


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
    """Quiet ``.duel`` bar identical to Report.tsx: numbers left/right around a green/orange bar."""
    total = won + lost
    draw.text((x, y), label, fill=INK, font=f_lbl)
    sub_txt = _pct(won, total) if total > 0 else ("sin datos" if lang == "es" else "no data")
    sw = draw.textlength(sub_txt, font=f_sub)
    draw.text((x + w - sw, y + 2), sub_txt, fill=MUTED, font=f_sub)

    row_y = y + 30
    num_w = 42
    bar_x = x + num_w + 8
    bar_w = w - 2 * (num_w + 8)
    bar_h = 14
    bar_y = row_y + 4

    w_str = str(won)
    l_str = str(lost)
    draw.text(
        (x + num_w - draw.textlength(w_str, font=f_lbl), row_y),
        w_str,
        fill=ME if won else MUTED,
        font=f_lbl,
    )
    draw.text((x + w - num_w, row_y), l_str, fill=RIVAL if lost else MUTED, font=f_lbl)

    draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), radius=4, fill=PANEL)
    if total > 0:
        w_won = int(round(bar_w * won / total))
        if won > 0 and lost > 0:
            w_won = max(6, min(bar_w - 8, w_won))
            draw.rounded_rectangle((bar_x, bar_y, bar_x + w_won, bar_y + bar_h), radius=4, fill=ME)
            draw.rounded_rectangle(
                (bar_x + w_won + 3, bar_y, bar_x + bar_w, bar_y + bar_h), radius=4, fill=RIVAL
            )
        elif won > 0:
            draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), radius=4, fill=ME)
        else:
            draw.rounded_rectangle(
                (bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), radius=4, fill=RIVAL
            )
    return y + 66


def _draw_footer(draw: ImageDraw.ImageDraw, page_num: int, total_pages: int, lang: str) -> None:
    f_foot = _font(16)
    left = "TT-data · Informe local de partido" if lang == "es" else "TT-data · Local match report"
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

    y = _draw_brand_bar(draw, "INFORME DE PARTIDO" if es else "MATCH REPORT")

    f_title = _font(36, bold=True)
    f_sub = _font(20)
    f_score_big = _font(54, bold=True)
    f_pill = _font(18, bold=True)
    f_h4 = _font(17, bold=True)
    f_h3 = _font(22, bold=True)
    f_body = _font(19)
    f_tip = _font(17)
    f_badge = _font(15, bold=True)

    stats = report_mod.match_summary(rep)
    games = rep.get("games") or stats.get("games") or []
    sets_me = sum(1 for a, b in games if a > b)
    sets_rv = sum(1 for a, b in games if b > a)

    pill_widths = [int(draw.textlength(f"{a}–{b}", font=f_pill)) + 18 for a, b in games[:7]]
    total_pw = sum(pill_widths) + 8 * max(0, len(pill_widths) - 1) if pill_widths else 0
    title_max_w = max(360, min(700, PAGE_W - 2 * MARGIN - total_pw - 24))
    title_lines = _wrap(draw, title, f_title, title_max_w, max_lines=2)
    ty = y
    for line in title_lines:
        draw.text((MARGIN, ty), line, fill=INK, font=f_title)
        ty += 44

    p_short = player_name[:18] + ("…" if len(player_name) > 18 else "")
    r_short = rival_name[:18] + ("…" if len(rival_name) > 18 else "")
    my_y = ty + 8
    f_pname = _font(20, bold=True)
    draw.ellipse((MARGIN, my_y + 6, MARGIN + 12, my_y + 18), fill=ME)
    draw.text((MARGIN + 20, my_y), p_short, fill=INK, font=f_pname)
    vs_x = MARGIN + 24 + int(draw.textlength(p_short, font=f_pname)) + 10
    draw.text((vs_x, my_y), "vs", fill=MUTED, font=f_sub)
    rv_x = vs_x + int(draw.textlength("vs", font=f_sub)) + 14
    draw.ellipse((rv_x, my_y + 6, rv_x + 12, my_y + 18), fill=RIVAL)
    draw.text((rv_x + 20, my_y), r_short, fill=INK, font=f_pname)

    score_str = (
        f"{sets_me} – {sets_rv}"
        if games
        else f"{stats['points_won']} – {stats['points_total'] - stats['points_won']}"
    )
    sw = draw.textlength(score_str, font=f_score_big)
    draw.text((PAGE_W - MARGIN - sw, y - 4), score_str, fill=INK, font=f_score_big)

    if games:
        px = PAGE_W - MARGIN - total_pw
        py = y + 66
        for (a, b), pw in zip(games[:7], pill_widths, strict=True):
            won_set = a > b
            draw.rounded_rectangle(
                (px, py, px + pw, py + 30),
                radius=8,
                fill=TINT if won_set else PANEL,
            )
            draw.text((px + 9, py + 4), f"{a}–{b}", fill=ACCENT if won_set else MUTED, font=f_pill)
            px += pw + 8

    y = max(my_y + 42, y + 114)
    draw.line((MARGIN, y, PAGE_W - MARGIN, y), fill=BORDER, width=1)
    y += 28

    kpi_w = (PAGE_W - 2 * MARGIN) // 4
    avg_hits = stats.get("avg_hits")
    kpis = [
        (
            "Puntos ganados" if es else "Points won",
            _pct(stats["points_won"], stats["points_total"]),
            f"{stats['points_won']} de {stats['points_total']}"
            if es
            else f"{stats['points_won']} of {stats['points_total']}",
            ACCENT,
        ),
        (
            "Con tu saque" if es else "On your serve",
            _pct(stats["serve_won"], stats["serve_total"]),
            f"{stats['serve_won']} de {stats['serve_total']}"
            if es
            else f"{stats['serve_won']} of {stats['serve_total']}",
            INK,
        ),
        (
            "Al resto" if es else "On receive",
            _pct(stats["return_won"], stats["return_total"]),
            f"{stats['return_won']} de {stats['return_total']}"
            if es
            else f"{stats['return_won']} of {stats['return_total']}",
            INK,
        ),
        (
            "Golpes por punto" if es else "Shots per rally",
            f"{avg_hits:.1f}" if avg_hits is not None else "—",
            f"{len([r for r in rep.get('rallies') or [] if r.get('winner') != 'none'])} "
            + ("jugadas" if es else "rallies"),
            INK,
        ),
    ]
    f_kval = _font(42, bold=True)
    f_ksub = _font(17)
    for i, (kl, kv, ks, col) in enumerate(kpis):
        kx = MARGIN + i * kpi_w
        if i > 0:
            draw.line((kx - 16, y + 6, kx - 16, y + 102), fill=BORDER, width=1)
        draw.text((kx, y), kl, fill=MUTED, font=f_h4)
        draw.text((kx, y + 26), kv, fill=col, font=f_kval)
        draw.text((kx, y + 80), ks, fill=MUTED, font=f_ksub)

    y += 128

    draw.text(
        (MARGIN, y),
        "QUÉ MEJORAR PRIMERO" if es else "WHAT TO WORK ON FIRST",
        fill=MUTED,
        font=f_h4,
    )
    y += 32

    focus_items = list(rep.get("focus") or [])[:3]
    if focus_items:
        for idx, item in enumerate(focus_items):
            hl, det, tip = _focus_text(item, lang)
            card_h = 114
            _draw_panel(
                draw,
                (MARGIN, y, PAGE_W - MARGIN, y + card_h),
                fill=PANEL,
                accent_left=RIVAL if idx == 0 else BORDER,
            )
            draw.text((MARGIN + 22, y + 14), hl, fill=INK, font=f_h3)

            if item.get("confidence") == "hint":
                conf_txt = "Indicio" if es else "Signal"
                cw = int(draw.textlength(conf_txt, font=f_badge)) + 18
                cx0 = PAGE_W - MARGIN - 16 - cw
                draw.rounded_rectangle((cx0, y + 14, cx0 + cw, y + 38), radius=9, fill=WHITE)
                draw.text((cx0 + 9, y + 17), conf_txt, fill=MUTED, font=f_badge)

            draw.text((MARGIN + 22, y + 48), det, fill=INK, font=f_body)
            tip_lines = _wrap(draw, tip, f_tip, PAGE_W - 2 * MARGIN - 44, max_lines=1)
            draw.text(
                (MARGIN + 22, y + 78), tip_lines[0] if tip_lines else "", fill=MUTED, font=f_tip
            )
            y += card_h + 12
    else:
        status = rep.get("focus_status")
        msg = (
            (
                "Sin un patrón dominante de fallos: partido equilibrado."
                if status == "balanced"
                else "Marca quién gana los puntos para ver qué mejorar primero."
            )
            if es
            else (
                "No single error pattern dominated — balanced match."
                if status == "balanced"
                else "Mark point winners to surface prioritized takeaways."
            )
        )
        _draw_panel(draw, (MARGIN, y, PAGE_W - MARGIN, y + 66), fill=PANEL)
        draw.text((MARGIN + 20, y + 22), msg, fill=MUTED, font=f_body)
        y += 80

    strength = rep.get("strength")
    if strength:
        st_hl, st_det = _strength_text(strength, lang)
        _draw_panel(draw, (MARGIN, y, PAGE_W - MARGIN, y + 58), fill=TINT)
        draw.ellipse((MARGIN + 18, y + 23, MARGIN + 30, y + 35), fill=ME)
        draw.text(
            (MARGIN + 40, y + 17), f"{st_hl} — {st_det}", fill=ACCENT, font=_font(20, bold=True)
        )
        y += 78
    else:
        y += 14

    opening = rep.get("opening") or {}
    if opening and y < PAGE_H - 340:
        draw.text(
            (MARGIN, y),
            "SAQUE, RESTO Y 3.ª BOLA" if es else "SERVE, RECEIVE & 3RD BALL",
            fill=MUTED,
            font=f_h4,
        )
        y += 32

        srv = opening.get("serve") or {}
        rcv = opening.get("receive") or {}
        thd = opening.get("third") or {}
        srv_depth = srv.get("by_depth") or {}
        rcv_depth = rcv.get("vs_depth") or {}
        thd_kind = thd.get("by_kind") or {}
        rcv_err_n = int((rcv.get("direct_errors") or {}).get("n") or 0)

        def _fmt_wl(b: dict) -> str:
            n, w = int(b.get("n") or 0), int(b.get("won") or 0)
            return f"{w}/{n} ({_pct(w, n)})" if n else "—"

        def _fmt_err(b: dict) -> str:
            n, e, w = int(b.get("n") or 0), int(b.get("errors") or 0), int(b.get("won") or 0)
            return (f"{e} fallos · {w}/{n}" if es else f"{e} err · {w}/{n}") if n else "—"

        rcv_total_lbl = (
            f"{rcv_err_n} {'fallos directos' if es else 'direct errors'} / {int(rcv.get('n') or 0)}"
            if rcv.get("n")
            else "—"
        )
        thd_err = int(thd.get("errors") or 0)
        thd_n = int(thd.get("n") or 0)
        thd_total_lbl = f"{thd_err} {'fallos' if es else 'errors'} / {thd_n}" if thd_n else "—"
        vs_short = _fmt_err(rcv_depth.get("short") or {})
        vs_long = _fmt_err(rcv_depth.get("long") or {})
        fh_err = _fmt_err(thd_kind.get("forehand") or {})
        bh_err = _fmt_err(thd_kind.get("backhand") or {})
        rows_data = [
            (
                "Tu saque" if es else "Your serve",
                [
                    (f"Total {_fmt_wl(srv)}", ME),
                    (
                        f"{'Corto' if es else 'Short'} {_fmt_wl(srv_depth.get('short') or {})}",
                        BORDER,
                    ),
                    (f"{'Largo' if es else 'Long'} {_fmt_wl(srv_depth.get('long') or {})}", BORDER),
                ],
            ),
            (
                "Tu resto" if es else "Your receive",
                [
                    (rcv_total_lbl, RIVAL if rcv_err_n else BORDER),
                    (f"{'Vs corto' if es else 'Vs short'} {vs_short}", BORDER),
                    (f"{'Vs largo' if es else 'Vs long'} {vs_long}", BORDER),
                ],
            ),
            (
                "Tu 3.ª bola" if es else "Your 3rd ball",
                [
                    (thd_total_lbl, ME if thd_err == 0 else RIVAL),
                    (f"{'Derecha' if es else 'Forehand'} {fh_err}", BORDER),
                    (f"{'Revés' if es else 'Backhand'} {bh_err}", BORDER),
                ],
            ),
        ]
        f_chip = _font(17)
        for rlbl, chips in rows_data:
            row_h = 60
            _draw_panel(draw, (MARGIN, y, PAGE_W - MARGIN, y + row_h), fill=PANEL, radius=10)
            draw.text((MARGIN + 18, y + 18), rlbl, fill=INK, font=_font(19, bold=True))
            cx = MARGIN + 175
            for c_txt, c_out in chips:
                if cx + draw.textlength(c_txt, font=f_chip) + 26 > PAGE_W - MARGIN - 10:
                    break
                c_ink = ACCENT if c_out == ME else (RIVAL if c_out == RIVAL else INK)
                cw = _draw_chip(
                    draw, cx, y + 13, c_txt, f_chip, fill=WHITE, outline=c_out, ink=c_ink
                )
                cx += cw + 10
            y += row_h + 10
        y += 14

    if focus_items and y < PAGE_H - 160:
        top_hl, _, top_tip = _focus_text(focus_items[0], lang)
        wrapped = _wrap(
            draw, f"{top_hl} — {top_tip}", f_tip, PAGE_W - 2 * MARGIN - 44, max_lines=2
        )
        box_h = min(56 + max(1, len(wrapped)) * 28, PAGE_H - 86 - y)
        if box_h >= 78:
            _draw_panel(
                draw,
                (MARGIN, y, PAGE_W - MARGIN, y + box_h),
                fill=TINT,
                accent_left=ACCENT,
            )
            hdr = "Para tu próximo entrenamiento" if es else "For your next practice session"
            draw.text((MARGIN + 22, y + 14), hdr, fill=ACCENT, font=_font(19, bold=True))
            ly = y + 46
            for ln in wrapped:
                draw.text((MARGIN + 22, ly), ln, fill=INK, font=f_tip)
                ly += 26

    _draw_footer(draw, 1, total_pages, lang)
    return img


def _court_project(
    x_cm: float, past_cm: float, height_cm: float, x0: int, y0: int, w: int, h: int
) -> tuple[int, int]:
    """Exact uniform-scale perspective projection from Court.tsx centered in ``(w, h)``."""
    behind, above, ahead, down = 480.0, 760.0, 0.526, 0.851
    away = past_cm + behind
    below = above - height_cm
    depth = away * ahead + below * down
    up = away * down - below * ahead
    sx = min(351.0, max(9.0, 180.0 + (x_cm - TABLE_WIDTH_CM / 2.0) / depth * 1063.0))
    sy = min(461.0, max(9.0, 254.0 - up / depth * 1063.0))
    scale = min(w / 360.0, h / 470.0)
    ox = x0 + (w - 360.0 * scale) / 2.0
    oy = y0 + (h - 470.0 * scale) / 2.0
    return int(round(ox + sx * scale)), int(round(oy + sy * scale))


def _draw_2d_shot_court(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    shots: list[dict],
    lang: str,
) -> None:
    """Draw the exact quiet perspective court from ``Court.tsx``."""
    es = lang == "es"
    half_len = TABLE_LENGTH_CM * 0.5

    def pt(x_cm: float, past_cm: float, z_cm: float = 0.0) -> tuple[int, int]:
        return _court_project(x_cm, past_cm, z_cm, x0, y0, w, h)

    draw.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=14, fill=FLOOR)

    surf = [
        pt(0.0, -half_len),
        pt(TABLE_WIDTH_CM, -half_len),
        pt(TABLE_WIDTH_CM, half_len),
        pt(0.0, half_len),
    ]
    draw.polygon(surf, fill=SURFACE)
    draw.line([*surf, surf[0]], fill=WHITE, width=4)
    draw.line(
        [pt(TABLE_WIDTH_CM / 2, -half_len), pt(TABLE_WIDTH_CM / 2, half_len)], fill=WHITE, width=2
    )

    for c in (1, 2):
        gx = TABLE_WIDTH_CM * c / 3.0
        draw.line([pt(gx, 0.0), pt(gx, half_len)], fill=(203, 224, 218), width=1)
    for r in (1, 2):
        gy = half_len * r / 3.0
        draw.line([pt(0.0, gy), pt(TABLE_WIDTH_CM, gy)], fill=(203, 224, 218), width=1)

    f_lbl = _font(15, bold=True)
    top_l = "Rival" if es else "Opponent"
    bot_l = "Tú" if es else "You"
    tx, ty = pt(TABLE_WIDTH_CM / 2, half_len + 46)
    bx, by = pt(TABLE_WIDTH_CM / 2, -half_len - 52)
    draw.text(
        (tx - draw.textlength(top_l, font=f_lbl) / 2, max(y0 + 12, ty - 10)),
        top_l,
        fill=MUTED,
        font=f_lbl,
    )
    draw.text(
        (bx - draw.textlength(bot_l, font=f_lbl) / 2, min(y0 + h - 26, by)),
        bot_l,
        fill=INK,
        font=f_lbl,
    )

    mine = [s for s in shots if s.get("mine") and s.get("ends")]
    for s in mine:
        ends = s.get("ends")
        land = s.get("land")
        miss_pt = s.get("miss")
        if ends == "in" and isinstance(land, (list, tuple)) and len(land) >= 2:
            lx = min(TABLE_WIDTH_CM - 2.0, max(2.0, float(land[0])))
            ly = min(half_len - 2.0, max(16.0, float(land[1])))
            px, py = pt(lx, ly)
            r = 6
            if s.get("guess"):
                draw.ellipse((px - r, py - r, px + r, py + r), fill=WHITE, outline=ME, width=2)
            else:
                draw.ellipse((px - r, py - r, px + r, py + r), fill=ME, outline=WHITE, width=2)
        elif ends == "out" and isinstance(miss_pt, (list, tuple)) and len(miss_pt) >= 2:
            px, py = pt(float(miss_pt[0]), float(miss_pt[1]))
            d = 6
            draw.line((px - d, py - d, px + d, py + d), fill=WHITE, width=6)
            draw.line((px - d, py + d, px + d, py - d), fill=WHITE, width=6)
            draw.line((px - d, py - d, px + d, py + d), fill=MISS_RED, width=3)
            draw.line((px - d, py + d, px + d, py - d), fill=MISS_RED, width=3)

    net_h = 30.0
    left_n, right_n = -14.0, TABLE_WIDTH_CM + 14.0
    net_poly = [
        pt(left_n, 0.0, 0.0),
        pt(left_n, 0.0, net_h),
        pt(right_n, 0.0, net_h),
        pt(right_n, 0.0, 0.0),
    ]
    draw.polygon(net_poly, outline=(124, 135, 144))
    for k in range(1, 20):
        nx = left_n + (right_n - left_n) * k / 20.0
        draw.line([pt(nx, 0.0, 0.0), pt(nx, 0.0, net_h)], fill=(156, 166, 174), width=1)
    draw.line([pt(left_n, 0.0, net_h), pt(right_n, 0.0, net_h)], fill=INK, width=3)

    for s in mine:
        miss_pt = s.get("miss")
        if s.get("ends") == "net" and isinstance(miss_pt, (list, tuple)) and len(miss_pt) >= 1:
            px, py = pt(float(miss_pt[0]), 0.0, net_h * 0.55)
            d = 5
            draw.line((px - d, py - d, px + d, py + d), fill=WHITE, width=5)
            draw.line((px - d, py + d, px + d, py - d), fill=WHITE, width=5)
            draw.line((px - d, py - d, px + d, py + d), fill=MISS_RED, width=3)
            draw.line((px - d, py + d, px + d, py - d), fill=MISS_RED, width=3)


def _draw_miss_heatmap_court(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    shots: list[dict],
    lang: str,
) -> None:
    """Draw a quiet borderless 3x3 miss-rate heatmap matching ``Shots.tsx``."""
    es = lang == "es"
    pad_x, pad_y = 14, 48
    gw = w - 2 * pad_x
    gh = h - 2 * pad_y
    gx0, gy0 = x0 + pad_x, y0 + pad_y

    f_lbl = _font(15, bold=True)
    f_cell = _font(24, bold=True)
    f_sub = _font(15)
    net_lbl = "Red" if es else "Net"
    end_lbl = "Tu fondo (vista desde tu lado)" if es else "Your baseline (your view)"
    draw.text(
        (gx0 + gw // 2 - draw.textlength(net_lbl, font=f_lbl) / 2, y0 + 10),
        net_lbl,
        fill=MUTED,
        font=f_lbl,
    )
    draw.line((gx0, gy0 - 10, gx0 + gw, gy0 - 10), fill=INK, width=3)
    draw.text(
        (gx0 + gw // 2 - draw.textlength(end_lbl, font=f_lbl) / 2, gy0 + gh + 16),
        end_lbl,
        fill=MUTED,
        font=f_lbl,
    )

    tot = [[0] * 3 for _ in range(3)]
    miss = [[0] * 3 for _ in range(3)]
    half_len = TABLE_LENGTH_CM * 0.5
    for i, s in enumerate(shots):
        land = s.get("land")
        if s.get("mine") or not isinstance(land, (list, tuple)) or len(land) < 2:
            continue
        lx, ly = float(land[0]), float(land[1])
        c = min(2, max(0, int((TABLE_WIDTH_CM - lx) / (TABLE_WIDTH_CM / 3.0))))
        r = min(2, max(0, int(ly / (half_len / 3.0))))
        tot[r][c] += 1
        nxt = (
            shots[i + 1]
            if i + 1 < len(shots) and shots[i + 1].get("rally") == s.get("rally")
            else None
        )
        if nxt is None or (nxt.get("mine") and nxt.get("ends") in ("net", "out")):
            miss[r][c] += 1

    cell_w = (gw - 16) // 3
    cell_h = (gh - 16) // 3
    max_rate = max(
        (miss[r][c] / tot[r][c] for r in range(3) for c in range(3) if tot[r][c] >= 2),
        default=0.5,
    )
    for r in range(3):
        for c in range(3):
            cx = gx0 + c * (cell_w + 8)
            cy = gy0 + r * (cell_h + 8)
            t_n, m_n = tot[r][c], miss[r][c]
            if t_n == 0:
                fill, ink = _HEAT_RAMP[0]
            else:
                rate = m_n / t_n
                step = min(
                    len(_HEAT_RAMP) - 1,
                    1 + int(rate / max(0.25, max_rate) * (len(_HEAT_RAMP) - 2)),
                )
                fill, ink = _HEAT_RAMP[step]
            draw.rounded_rectangle((cx, cy, cx + cell_w, cy + cell_h), radius=10, fill=fill)
            main_t = _pct(m_n, t_n) if t_n >= 2 else (f"{m_n}/{t_n}" if t_n else "—")
            mw = draw.textlength(main_t, font=f_cell)
            draw.text(
                (cx + (cell_w - mw) / 2, cy + cell_h // 2 - 22), main_t, fill=ink, font=f_cell
            )
            if t_n:
                sub_t = f"{m_n} de {t_n}" if es else f"{m_n} of {t_n}"
                sw = draw.textlength(sub_t, font=f_sub)
                draw.text(
                    (cx + (cell_w - sw) / 2, cy + cell_h // 2 + 12), sub_t, fill=ink, font=f_sub
                )


SLATE_PUSH = (100, 116, 139)  # muted slate for push/chop responses


def _spin_note_text(note: dict, lang: str) -> str | None:
    es = lang == "es"
    nid = str(note.get("id") or "")
    if nid in ("back_lift_wins", "back_lift_risky"):
        lw, ls, lp = note["lift_won"], note["lift_scored"], note["lift_pct"]
        pw, ps, pp = note["push_won"], note["push_scored"], note["push_pct"]
        tail_es = "abre antes." if nid == "back_lift_wins" else "afina la apertura."
        tail_en = "open earlier." if nid == "back_lift_wins" else "sharpen opening."
        if es:
            return (
                f"Al levantar cortada ganas {lp}% ({lw}/{ls}) "
                f"vs {pp}% cortando ({pw}/{ps}): {tail_es}"
            )
        return f"Lifting backspin wins {lp}% ({lw}/{ls}) vs {pp}% pushing ({pw}/{ps}): {tail_en}"
    if nid == "back_conservative":
        return (
            f"Ante cortada sueles seguir cortando ({note['push_pct']}%, {note['push_n']} veces) "
            f"y abres solo {note['lift_n']}."
            if es
            else f"Against backspin you mostly push back ({note['push_pct']}%, {note['push_n']}×) "
            f"and open only {note['lift_n']}×."
        )
    if nid == "back_aggressive":
        return (
            f"Buscas abrir a menudo ante cortada ({note['lift_pct']}%, {note['lift_n']} veces)."
            if es
            else f"You open up often against backspin ({note['lift_pct']}%, {note['lift_n']}×)."
        )
    if nid == "back_miss_net":
        return (
            f"Tus fallos ante cortada van sobre todo a la red ({note['net']} de {note['total']}): "
            "eleva un poco más la bola."
            if es
            else f"Most backspin misses hit the net ({note['net']}/{note['total']}): "
            "lift a bit higher."
        )
    if nid == "back_miss_out":
        return (
            f"Tus fallos ante cortada se van fuera ({note['out']} de {note['total']}): "
            "cierra un poco el ángulo de pala."
            if es
            else f"Most backspin misses go long/out ({note['out']}/{note['total']}): "
            "close your blade."
        )
    if nid == "top_solid":
        return (
            f"Ante liftada respondes muy sólido bloqueando o contragolpeando: "
            f"{note['won']}/{note['scored']} pts ({note['pct']}%)."
            if es
            else f"Solid vs topspin when blocking/countering: "
            f"{note['won']}/{note['scored']} pts ({note['pct']}%)."
        )
    if nid == "top_miss_high":
        return (
            f"Te cuesta controlar la liftada: fallas {note['miss']} de {note['total']} "
            f"({note['miss_pct']}%)."
            if es
            else f"Tough to control topspin: {note['miss']} of {note['total']} missed "
            f"({note['miss_pct']}%)."
        )
    return None


def _draw_spin_response_panel(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    sr: dict,
    lang: str,
) -> None:
    """Draw the backspin/topspin response breakdown + tactical reading on Page 2."""
    es = lang == "es"
    f_card_t = _font(18, bold=True)
    f_count = _font(15)
    f_row_b = _font(16, bold=True)
    f_row = _font(15)
    f_note = _font(15)
    y = y0
    y_max = y0 + h

    groups_cfg = [
        (
            "Ante bola cortada" if es else "Against backspin",
            sr.get("vs_back") or {},
            True,
        ),
        (
            "Ante bola liftada" if es else "Against topspin",
            sr.get("vs_top") or {},
            False,
        ),
    ]
    for gtitle, grp, is_back in groups_cfg:
        gn = int(grp.get("n") or 0)
        if gn < 5:
            continue
        top_b = grp.get("top") or {}
        back_b = grp.get("back") or {}
        miss_b = grp.get("miss") or {}
        n_top = int(top_b.get("n") or 0)
        n_back = int(back_b.get("n") or 0)
        n_miss = int(miss_b.get("n") or 0)
        denom = n_top + n_back + n_miss or gn

        card_h = 192
        if y + card_h > y_max:
            break
        draw.rounded_rectangle((x0, y, x0 + w, y + card_h), radius=12, fill=PANEL)
        draw.text((x0 + 16, y + 14), gtitle, fill=INK, font=f_card_t)
        cnt_t = f"{gn} bolas" if es else f"{gn} balls"
        draw.text(
            (x0 + w - 16 - draw.textlength(cnt_t, font=f_count), y + 17),
            cnt_t,
            fill=MUTED,
            font=f_count,
        )

        # 3-segment proportional bar (reserves min_w per active segment so sum never overflows)
        bx0, bx1, by0, bh = x0 + 16, x0 + w - 16, y + 46, 13
        bw = bx1 - bx0
        draw.rounded_rectangle((bx0, by0, bx1, by0 + bh), radius=6, fill=BORDER)
        segs = [(n_top, ME), (n_back, SLATE_PUSH), (n_miss, RIVAL)]
        active = [(v, c) for v, c in segs if v > 0]
        if active and bw > 0:
            gap = 4
            n_act = len(active)
            avail = max(0, bw - gap * (n_act - 1))
            min_w = min(8, avail // n_act)
            rem = max(0, avail - min_w * n_act)
            tot_v = sum(v for v, _ in active)
            used = 0
            cx = bx0
            for idx_s, (sv, scol) in enumerate(active):
                if idx_s == n_act - 1:
                    sw = max(0, avail - used)
                else:
                    sw = min(avail - used, min_w + int(round(rem * sv / tot_v)))
                used += sw
                if sw > 0 and cx <= bx1:
                    draw.rounded_rectangle(
                        (cx, by0, min(bx1, cx + sw), by0 + bh), radius=5, fill=scol
                    )
                cx += sw + gap

        # 3 crisp rows (always use pure_back_* for fair unique-rally win rate)
        push_w = int(grp.get("pure_back_won") or 0)
        push_s = int(grp.get("pure_back_scored") or 0)
        top_w = int(top_b.get("rallies_won") or 0)
        top_s = int(top_b.get("rallies_scored") or 0)
        fh = int((top_b.get("by_kind") or {}).get("forehand") or 0)
        bh_k = int((top_b.get("by_kind") or {}).get("backhand") or 0)

        top_lbl = ("La levantas" if es else "You lift") if is_back else (
            "Bloqueo / topspin" if es else "Block / topspin"
        )
        back_lbl = ("La cortas de nuevo" if es else "You push back") if is_back else (
            "La cortas" if es else "You chop / push"
        )
        miss_lbl = "La fallas" if es else "Missed"

        top_right = (
            f"{'ganas' if es else 'win'} {top_w}/{top_s} ({_pct(top_w, top_s)})"
            if top_s >= 3
            else ""
        )
        if is_back and fh + bh_k > 0:
            k_tag = f"{'Der' if es else 'FH'} {fh} · {'Rev' if es else 'BH'} {bh_k}"
            top_right = f"{top_right} · {k_tag}" if top_right else k_tag
        back_right = (
            f"{'ganas' if es else 'win'} {push_w}/{push_s} ({_pct(push_w, push_s)})"
            if push_s >= 3
            else ""
        )
        m_parts = []
        if int(miss_b.get("net") or 0) > 0:
            m_parts.append(f"{miss_b['net']} {'red' if es else 'net'}")
        if int(miss_b.get("out") or 0) > 0:
            m_parts.append(f"{miss_b['out']} {'fuera' if es else 'out'}")
        if int(miss_b.get("no_touch") or 0) > 0:
            m_parts.append(f"{miss_b['no_touch']} {'sin tocar' if es else 'no touch'}")
        miss_right = " · ".join(m_parts)

        rows_info = [
            (ME, top_lbl, f"{n_top} ({_pct(n_top, denom)})", top_right),
            (SLATE_PUSH, back_lbl, f"{n_back} ({_pct(n_back, denom)})", back_right),
            (RIVAL, miss_lbl, f"{n_miss} ({_pct(n_miss, denom)})", miss_right),
        ]
        ry = y + 74
        for dot_c, lbl_t, cnt_val, right_t in rows_info:
            draw.ellipse((x0 + 18, ry + 5, x0 + 28, ry + 15), fill=dot_c)
            draw.text((x0 + 36, ry), lbl_t, fill=INK, font=f_row_b)
            lw = int(draw.textlength(lbl_t, font=f_row_b))
            draw.text((x0 + 44 + lw, ry + 1), cnt_val, fill=MUTED, font=f_row)
            if right_t:
                rw = draw.textlength(right_t, font=f_row)
                draw.text((x0 + w - 16 - rw, ry + 1), right_t, fill=MUTED, font=f_row)
            ry += 36

        y += card_h + 14

    notes = [
        txt
        for txt in (_spin_note_text(n, lang) for n in (sr.get("notes") or []))
        if txt
    ][:2]
    if notes and y + 66 <= y_max:
        avail_h = y_max - y
        wrapped_all: list[str] = []
        for idx_n, nt in enumerate(notes):
            max_l = 2 if len(notes) > 1 else 3
            lines = _wrap(draw, f"• {nt}", f_note, w - 34, max_lines=max_l)
            wrapped_all.extend(lines)
            if idx_n == 0 and len(notes) > 1:
                wrapped_all.append("")
        if wrapped_all and wrapped_all[-1] == "":
            wrapped_all.pop()
        line_h = 22
        box_h = min(avail_h, 48 + len(wrapped_all) * line_h)
        _draw_panel(draw, (x0, y, x0 + w, y + box_h), fill=TINT, accent_left=ACCENT)
        draw.text(
            (x0 + 18, y + 12),
            "Lectura táctica" if es else "Tactical reading",
            fill=ACCENT,
            font=_font(16, bold=True),
        )
        ly = y + 38
        for ln in wrapped_all:
            if ly + line_h > y + box_h - 6:
                break
            if ln:
                draw.text((x0 + 18, ly), ln, fill=INK, font=f_note)
                ly += line_h
            else:
                ly += 8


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

    short_title = title if len(title) <= 34 else f"{title[:33].rstrip()}…"
    y = _draw_brand_bar(
        draw,
        f"MAPA Y DETALLE · {short_title}" if es else f"COURT MAP & DETAIL · {short_title}",
    )

    f_h4 = _font(17, bold=True)
    f_lbl = _font(18, bold=True)
    f_sub = _font(17)

    shots = list(rep.get("shots") or [])
    rallies_all = list(rep.get("rallies") or [])
    if "spin_response" in rep:
        spin_resp = rep.get("spin_response")
    else:
        spin_resp = insights.spin_response_of(rallies_all, shots) if shots else None
    has_spin_panel = bool(
        spin_resp
        and (
            int((spin_resp.get("vs_back") or {}).get("n") or 0) >= 5
            or int((spin_resp.get("vs_top") or {}).get("n") or 0) >= 5
        )
    )

    court_w = (PAGE_W - 2 * MARGIN - 36) // 2
    court_h = 540
    right_x = MARGIN + court_w + 36

    draw.text(
        (MARGIN, y),
        "DÓNDE VAN TUS BOLAS" if es else "WHERE YOUR BALLS GO",
        fill=MUTED,
        font=f_h4,
    )
    draw.text(
        (right_x, y),
        (
            "CÓMO RESPONDES AL EFECTO"
            if es
            else "HOW YOU ANSWER SPIN"
        )
        if has_spin_panel
        else ("BOLAS DEL RIVAL QUE FALLAS" if es else "INCOMING BALLS YOU MISS"),
        fill=MUTED,
        font=f_h4,
    )
    y += 32

    _draw_2d_shot_court(draw, MARGIN, y, court_w, court_h, shots, lang)
    if has_spin_panel and spin_resp:
        _draw_spin_response_panel(draw, right_x, y, court_w, court_h + 84, spin_resp, lang)
    else:
        _draw_miss_heatmap_court(draw, right_x, y, court_w, court_h, shots, lang)

    y += court_h + 18
    mine_shots = [s for s in shots if s.get("mine") and s.get("ends")]
    n_in = sum(1 for s in mine_shots if s.get("ends") == "in")
    n_net = sum(1 for s in mine_shots if s.get("ends") == "net")
    n_out = sum(1 for s in mine_shots if s.get("ends") == "out")
    fates = [
        ("Dentro" if es else "In", n_in, ME),
        ("A la red" if es else "Net", n_net, MISS_RED),
        ("Fuera" if es else "Out", n_out, MISS_RED),
    ]
    fw = (court_w - 16) // 3
    f_fnum = _font(26, bold=True)
    f_flbl = _font(15)
    for fi, (fl, fn, fcol) in enumerate(fates):
        fx = MARGIN + fi * (fw + 8)
        draw.rounded_rectangle((fx, y, fx + fw, y + 66), radius=10, fill=PANEL)
        v_t = str(fn)
        draw.text(
            (fx + (fw - draw.textlength(v_t, font=f_fnum)) / 2, y + 8),
            v_t,
            fill=fcol,
            font=f_fnum,
        )
        draw.text(
            (fx + (fw - draw.textlength(fl, font=f_flbl)) / 2, y + 40),
            fl,
            fill=MUTED,
            font=f_flbl,
        )

    if not has_spin_panel:
        leg_r = (
            "Más oscuro = mayor tasa de fallo en esa zona."
            if es
            else "Darker = higher miss rate in that zone."
        )
        draw.text((right_x + 12, y + 22), leg_r, fill=MUTED, font=f_sub)

    y += 96
    draw.line((MARGIN, y, PAGE_W - MARGIN, y), fill=BORDER, width=1)
    y += 28

    col_w = (PAGE_W - 2 * MARGIN - 56) // 2
    col_l_x = MARGIN
    col_r_x = MARGIN + col_w + 56
    draw.line((MARGIN + col_w + 28, y, MARGIN + col_w + 28, PAGE_H - 96), fill=BORDER, width=1)

    rallies = [r for r in rallies_all if r.get("winner") in ("me", "rival")]
    phase_defs = (
        ("Saque y resto (1–2 golpes)" if es else "Serve & receive (1–2 shots)", "start"),
        ("3.º y 4.º golpe" if es else "3rd & 4th ball", "early"),
        ("Peloteo largo (5+ golpes)" if es else "Long rallies (5+ shots)", "long"),
    )
    ly = y
    draw.text(
        (col_l_x, ly),
        "SEGÚN CUÁNTO DURA EL PUNTO" if es else "BY RALLY LENGTH",
        fill=MUTED,
        font=f_h4,
    )
    f_leg = _font(14)
    l_leg = "ganados · perdidos" if es else "won · lost"
    draw.text(
        (col_l_x + col_w - draw.textlength(l_leg, font=f_leg), ly + 3),
        l_leg,
        fill=MUTED,
        font=f_leg,
    )
    ly += 34
    for plbl, pkey in phase_defs:
        sub = [r for r in rallies if r.get("phase") == pkey]
        won = sum(1 for r in sub if r.get("winner") == "me")
        lost = sum(1 for r in sub if r.get("winner") == "rival")
        ly = _draw_duel_bar(draw, col_l_x, ly, col_w, plbl, won, lost, f_lbl, f_sub, lang)

    sets_list = sorted({int(r["set"]) for r in rallies if r.get("set") is not None})
    if sets_list and ly + 100 < PAGE_H - 90:
        ly += 18
        draw.text((col_l_x, ly), "POR SET" if es else "BY GAME", fill=MUTED, font=f_h4)
        ly += 34
        for snum in sets_list[:5]:
            if ly + 62 > PAGE_H - 86:
                break
            sub = [r for r in rallies if r.get("set") == snum]
            won = sum(1 for r in sub if r.get("winner") == "me")
            lost = sum(1 for r in sub if r.get("winner") == "rival")
            slbl = f"Set {snum}" if es else f"Game {snum}"
            ly = _draw_duel_bar(draw, col_l_x, ly, col_w, slbl, won, lost, f_lbl, f_sub, lang)

    ry = y
    draw.text(
        (col_r_x, ry),
        "FIABILIDAD POR GOLPE" if es else "ACCURACY BY STROKE",
        fill=MUTED,
        font=f_h4,
    )
    r_leg = "dentro · fallos" if es else "in · misses"
    draw.text(
        (col_r_x + col_w - draw.textlength(r_leg, font=f_leg), ry + 3),
        r_leg,
        fill=MUTED,
        font=f_leg,
    )
    ry += 34
    for slbl, skey in (
        ("Derecha" if es else "Forehand", "forehand"),
        ("Revés" if es else "Backhand", "backhand"),
        ("Saque" if es else "Serve", "serve"),
    ):
        sub = [s for s in mine_shots if s.get("kind") == skey]
        s_in = sum(1 for s in sub if s.get("ends") == "in")
        s_bad = len(sub) - s_in
        ry = _draw_duel_bar(draw, col_r_x, ry, col_w, slbl, s_in, s_bad, f_lbl, f_sub, lang)

    # Bottom-right secondary block: how incoming rival balls are missed (net / out / no touch)
    miss_net = miss_out = miss_none = 0
    for i, s in enumerate(shots):
        if s.get("mine") or s.get("ends") != "in":
            continue
        nxt = (
            shots[i + 1]
            if i + 1 < len(shots) and shots[i + 1].get("rally") == s.get("rally")
            else None
        )
        if nxt is None or not nxt.get("mine"):
            if s.get("last"):
                miss_none += 1
        elif nxt.get("ends") == "net":
            miss_net += 1
        elif nxt.get("ends") == "out":
            miss_out += 1

    tot_missed = miss_net + miss_out + miss_none
    if tot_missed > 0 and ry + 180 < PAGE_H - 90:
        ry += 18
        draw.text(
            (col_r_x, ry),
            "CÓMO FALLAS LAS BOLAS DEL RIVAL" if es else "HOW YOU MISS OPPONENT BALLS",
            fill=MUTED,
            font=f_h4,
        )
        ry += 34
        for mlbl, mval in (
            ("A la red" if es else "Into the net", miss_net),
            ("Fuera" if es else "Out", miss_out),
            ("Sin devolver" if es else "No return", miss_none),
        ):
            pct_t = f"{mval} de {tot_missed} ({_pct(mval, tot_missed)})" if es else (
                f"{mval} of {tot_missed} ({_pct(mval, tot_missed)})"
            )
            draw.text((col_r_x, ry), mlbl, fill=INK, font=f_lbl)
            pw = draw.textlength(pct_t, font=f_sub)
            draw.text((col_r_x + col_w - pw, ry + 1), pct_t, fill=MUTED, font=f_sub)
            by = ry + 30
            draw.rounded_rectangle((col_r_x, by, col_r_x + col_w, by + 11), radius=5, fill=PANEL)
            if mval > 0:
                fill_w = max(10, int(col_w * mval / tot_missed))
                draw.rounded_rectangle(
                    (col_r_x, by, col_r_x + fill_w, by + 11), radius=5, fill=RIVAL
                )
            ry += 56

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
