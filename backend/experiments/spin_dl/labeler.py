"""Fast blind slow-motion labeling app for real strokes and serves (Ground Truth).

Run from ``backend/``:
    uv run python -m experiments.spin_dl.labeler
Opens on http://127.0.0.1:18766 (separate from the main TT-data app).
NEVER displays any model or v1 spin prediction so labeling is 100% blind.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from experiments.spin_dl.sim import RealStrokeSample, extract_real_strokes


class SpinLabelInput(BaseModel):
    item_id: str
    top_back: Literal["top", "back", "neutral", "unclear"]
    side: Literal["left", "right", "none", "unclear"] = "unclear"


def build_blind_queue(
    samples: list[RealStrokeSample],
    target_total: int = 240,
    retest_fraction: float = 0.15,
    seed: int = 42,
) -> list[dict]:
    """Stratified blind queue across matches, serves/rallies, and v1 coverage."""
    rng = np.random.default_rng(seed)
    by_stratum: dict[tuple[str, bool, bool], list[RealStrokeSample]] = {}
    for s in samples:
        key = (s.match_id, s.is_serve, s.v1_spin is not None)
        by_stratum.setdefault(key, []).append(s)

    strata = sorted(by_stratum.keys())
    if not strata:
        return []

    # Round-robin stratified sampling so serves, unclassified strokes, and all matches are balanced
    for k in strata:
        idx = rng.permutation(len(by_stratum[k]))
        by_stratum[k] = [by_stratum[k][i] for i in idx]

    picked: list[RealStrokeSample] = []
    cursors = dict.fromkeys(strata, 0)
    while len(picked) < target_total:
        added = False
        for k in strata:
            c = cursors[k]
            if c < len(by_stratum[k]):
                picked.append(by_stratum[k][c])
                cursors[k] = c + 1
                added = True
                if len(picked) >= target_total:
                    break
        if not added:
            break

    def pack(s: RealStrokeSample, item_id: str, is_retest: bool = False) -> dict:
        return dict(
            item_id=item_id,
            stroke_key=f"{s.match_id}:r{s.rally}:s{s.stroke_idx}",
            match_id=s.match_id,
            match_name=s.match_name,
            rally=s.rally,
            stroke_idx=s.stroke_idx,
            is_serve=s.is_serve,
            mine=s.mine,
            t_hit=round(s.t_hit, 3),
            t_bounce=round(s.t_bounce, 3),
            t_next=round(s.t_next, 3),
            clip_start=round(max(0.0, s.t_hit - 0.35), 3),
            clip_end=round(s.t_next + 0.35, 3),
            is_retest=is_retest,
        )

    order = rng.permutation(len(picked))
    items = [pack(picked[i], f"gt_{n:04d}") for n, i in enumerate(order)]

    # Append blind intra-rater duplicates at the end
    n_retest = max(0, int(round(len(items) * retest_fraction)))
    if n_retest > 0 and len(picked) > 0:
        re_idx = rng.choice(len(picked), size=min(n_retest, len(picked)), replace=False)
        for j, i in enumerate(re_idx):
            items.append(pack(picked[i], f"re_{j:04d}", is_retest=True))
    return items


def _atomic_write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def create_labeler_app(data_dir: Path, queue_items: list[dict] | None = None) -> FastAPI:
    out_dir = data_dir / "tools" / "spin_dl"
    queue_path = out_dir / "label_queue.json"
    labels_path = out_dir / "labels_real.json"

    if queue_items is not None:
        queue = list(queue_items)
    elif queue_path.exists():
        queue = json.loads(queue_path.read_text(encoding="utf-8"))
    else:
        samples = extract_real_strokes(data_dir, min_pre=2, min_post=2)
        queue = build_blind_queue(samples)
        _atomic_write(queue_path, queue)

    by_id = {item["item_id"]: item for item in queue}
    valid_match_ids = {item["match_id"] for item in queue}

    def read_labels() -> dict[str, dict]:
        if not labels_path.exists():
            return {}
        try:
            raw = json.loads(labels_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, ValueError):
            return {}

    app = FastAPI(title="TT-data Blind Spin Labeler")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _HTML

    @app.get("/api/queue")
    def get_queue() -> dict:
        return dict(items=queue, labels=read_labels())

    @app.post("/api/labels")
    def save_label(body: SpinLabelInput) -> dict:
        item = by_id.get(body.item_id)
        if not item:
            raise HTTPException(404, "Item not in queue")
        labels = read_labels()
        labels[body.item_id] = dict(
            stroke_key=item["stroke_key"],
            match_id=item["match_id"],
            rally=item["rally"],
            stroke_idx=item["stroke_idx"],
            is_serve=item["is_serve"],
            is_retest=item["is_retest"],
            top_back=body.top_back,
            side=body.side,
        )
        _atomic_write(labels_path, labels)
        return dict(saved=len(labels), total=len(queue))

    @app.get("/api/video/{match_id}")
    def get_video(match_id: str) -> FileResponse:
        if match_id not in valid_match_ids:
            raise HTTPException(404, "Video not found")
        video = data_dir / "matches" / match_id / "match.mp4"
        if not video.is_file():
            raise HTTPException(404, "Video not found")
        return FileResponse(video, media_type="video/mp4")

    return app


_HTML = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TT-data · Etiquetado ciego de efecto</title>
<style>
  :root { color-scheme: dark; --bg:#0f1115; --card:#171a21; --line:#292e3a; --txt:#eceff4;
    --muted:#9aa3b2; --acc:#2b8a6e; --warn:#d97706; }
  * { box-sizing: border-box; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--txt);
    font:15px/1.45 system-ui,sans-serif; max-width:960px; margin-inline:auto; }
  header { display:flex; justify-content:space-between; align-items:center; gap:12px;
    margin-bottom:12px; flex-wrap:wrap; }
  h1 { font-size:18px; margin:0; }
  .pill { background:var(--card); border:1px solid var(--line); border-radius:999px;
    padding:4px 12px; font-size:13px; color:var(--muted); }
  .stage { position:relative; background:#000; border-radius:10px; overflow:hidden;
    border:1px solid var(--line); }
  video { width:100%; display:block; max-height:58vh; object-fit:contain; }
  .cue { position:absolute; top:12px; left:12px; padding:6px 12px; border-radius:8px;
    background:rgba(0,0,0,.72); font-weight:600; font-size:14px; border:1px solid var(--line); }
  .cue.hit { background:rgba(220,38,38,.88); border-color:#fca5a5; }
  .cue.bounce { background:rgba(217,119,6,.88); border-color:#fde68a; }
  .bar { height:6px; background:#222; position:relative; }
  .bar .prog { height:100%; background:var(--acc); width:0%; }
  .bar .mark { position:absolute; top:-2px; width:4px; height:10px; border-radius:2px; }
  .panel { background:var(--card); border:1px solid var(--line); border-radius:10px;
    padding:14px; margin-top:12px; display:grid; gap:12px; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .lbl { font-size:13px; color:var(--muted); min-width:110px; }
  button { background:#232834; color:var(--txt); border:1px solid var(--line);
    border-radius:8px; padding:8px 14px; font:inherit; cursor:pointer; }
  button:hover { border-color:#5b657a; }
  button.on { background:var(--acc); border-color:#5eead4; color:#fff; font-weight:600; }
  button.primary { background:#2563eb; border-color:#60a5fa; color:#fff; font-weight:600; }
  kbd { background:#111318; border:1px solid #3a4152; border-radius:4px; padding:1px 5px;
    font-size:12px; margin-right:4px; }
  .small { font-size:13px; color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>Etiquetado ciego de efecto (Ground Truth)</h1>
  <div class="row">
    <span class="pill" id="prog">Cargando…</span>
    <span class="pill" id="speed">0.5×</span>
  </div>
</header>
<div class="stage">
  <video id="vid" muted playsinline></video>
  <div class="cue" id="cue">Esperando clip…</div>
  <div class="bar">
    <div class="prog" id="barProg"></div>
    <div class="mark" id="markHit" style="background:#ef4444"></div>
    <div class="mark" id="markBounce" style="background:#f59e0b"></div>
  </div>
</div>
<div class="panel">
  <div class="small" id="meta"></div>
  <div class="row">
    <span class="lbl">Efecto principal:</span>
    <button data-tb="top"><kbd>T</kbd> Liftada (Topspin)</button>
    <button data-tb="back"><kbd>B</kbd> Cortada (Backspin)</button>
    <button data-tb="neutral"><kbd>N</kbd> Plana / Sin efecto</button>
    <button data-tb="unclear"><kbd>?</kbd> Dudosa / No se ve</button>
  </div>
  <div class="row">
    <span class="lbl">Lateral (opc.):</span>
    <button data-sd="left"><kbd>L</kbd> Izq</button>
    <button data-sd="right"><kbd>R</kbd> Der</button>
    <button data-sd="none"><kbd>0</kbd> Sin lateral</button>
    <button data-sd="unclear">Sin marcar</button>
  </div>
  <div class="row" style="justify-content:space-between">
    <div class="row">
      <button id="prevBtn"><kbd>⌫</kbd> Anterior</button>
      <button id="replayBtn"><kbd>A</kbd> Repetir</button>
      <button id="speedBtn"><kbd>S</kbd> Velocidad</button>
    </div>
    <button class="primary" id="nextBtn"><kbd>Enter</kbd> Guardar y siguiente →</button>
  </div>
  <div class="small">
    Fíjate en el golpe marcado en rojo (<strong>GOLPE</strong>) y cómo reacciona la bola en el
    <strong>BOTE</strong> amarillo. Pulsa T/B/N/?, opcionalmente L/R/0, y luego Enter o Espacio.
  </div>
</div>
<script>
const SPEEDS = [0.25, 0.5, 1.0];
let speedIdx = 1, items = [], labels = {}, idx = 0, curTb = null, curSd = "unclear";
const vid = document.getElementById("vid");
const cue = document.getElementById("cue");
const barProg = document.getElementById("barProg");
const markHit = document.getElementById("markHit");
const markBounce = document.getElementById("markBounce");

function syncButtons() {
  document.querySelectorAll("[data-tb]").forEach(
    b => b.classList.toggle("on", b.dataset.tb === curTb)
  );
  document.querySelectorAll("[data-sd]").forEach(
    b => b.classList.toggle("on", b.dataset.sd === curSd)
  );
}

function playClip(it) {
  vid.currentTime = it.clip_start;
  vid.playbackRate = SPEEDS[speedIdx];
  vid.play();
}

function loadItem(i) {
  if (!items.length) return;
  idx = Math.max(0, Math.min(items.length - 1, i));
  const it = items[idx];
  const saved = labels[it.item_id];
  curTb = saved ? saved.top_back : null;
  curSd = saved ? saved.side : "unclear";
  syncButtons();
  const done = Object.keys(labels).length;
  document.getElementById("prog").textContent = `${done} / ${items.length} (#${idx + 1})`;
  const kind = it.is_serve ? "SAQUE" : "PELOTEO";
  const who = it.mine ? "Tuyo" : "Del rival";
  document.getElementById("meta").textContent =
    `${kind} · ${who} · ${it.match_name} · punto #${it.rally + 1} ` +
    `(golpe ${it.t_hit}s → bote ${it.t_bounce}s)`;
  const span = Math.max(0.1, it.clip_end - it.clip_start);
  markHit.style.left = `${100 * (it.t_hit - it.clip_start) / span}%`;
  markBounce.style.left = `${100 * (it.t_bounce - it.clip_start) / span}%`;
  const url = `/api/video/${encodeURIComponent(it.match_id)}`;
  if (!vid.src.endsWith(url)) {
    vid.src = url;
    vid.onloadedmetadata = () => playClip(it);
  } else {
    playClip(it);
  }
}

function tick() {
  const it = items[idx];
  if (it && vid.readyState >= 2) {
    const t = vid.currentTime;
    if (t >= it.clip_end || t < it.clip_start - 0.1) { vid.currentTime = it.clip_start; }
    const span = Math.max(0.1, it.clip_end - it.clip_start);
    const pct = Math.max(0, Math.min(100, 100 * (t - it.clip_start) / span));
    barProg.style.width = `${pct}%`;
    if (Math.abs(t - it.t_hit) < 0.10) {
      cue.textContent = it.is_serve ? "● SAQUE (fíjate aquí)" : "● GOLPE (fíjate aquí)";
      cue.className = "cue hit";
    } else if (Math.abs(t - it.t_bounce) < 0.10) {
      cue.textContent = "● BOTE EN MESA";
      cue.className = "cue bounce";
    } else {
      cue.textContent = t < it.t_hit ? "Antes del golpe"
        : (t < it.t_bounce ? "En vuelo…" : "Después del bote");
      cue.className = "cue";
    }
  }
  requestAnimationFrame(tick);
}

async function saveAndNext() {
  if (!curTb || !items[idx]) return;
  const it = items[idx];
  const payload = { item_id: it.item_id, top_back: curTb, side: curSd };
  const res = await fetch("/api/labels", {
    method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(payload)
  });
  if (!res.ok) {
    document.getElementById("prog").textContent = "Error al guardar, reintenta.";
    return;
  }
  labels[it.item_id] = { top_back: curTb, side: curSd };
  if (idx + 1 < items.length) {
    loadItem(idx + 1);
  } else {
    const n = Object.keys(labels).length;
    document.getElementById("prog").textContent = `¡Completado! ${n}/${items.length}`;
  }
}

document.querySelectorAll("[data-tb]").forEach(b => {
  b.onclick = () => { curTb = b.dataset.tb; syncButtons(); };
});
document.querySelectorAll("[data-sd]").forEach(b => {
  b.onclick = () => { curSd = b.dataset.sd; syncButtons(); };
});
document.getElementById("nextBtn").onclick = saveAndNext;
document.getElementById("prevBtn").onclick = () => loadItem(idx - 1);
document.getElementById("replayBtn").onclick = () => { if (items[idx]) playClip(items[idx]); };
document.getElementById("speedBtn").onclick = () => {
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  vid.playbackRate = SPEEDS[speedIdx];
  document.getElementById("speed").textContent = `${SPEEDS[speedIdx]}×`;
};

window.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k === "t") { curTb = "top"; syncButtons(); }
  else if (k === "b") { curTb = "back"; syncButtons(); }
  else if (k === "n") { curTb = "neutral"; syncButtons(); }
  else if (k === "?" || k === "/") { curTb = "unclear"; syncButtons(); }
  else if (k === "l") { curSd = "left"; syncButtons(); }
  else if (k === "r") { curSd = "right"; syncButtons(); }
  else if (k === "0") { curSd = "none"; syncButtons(); }
  else if (k === "enter" || k === " ") { e.preventDefault(); saveAndNext(); }
  else if (k === "backspace") { e.preventDefault(); loadItem(idx - 1); }
  else if (k === "a") { if (items[idx]) playClip(items[idx]); }
  else if (k === "s") { document.getElementById("speedBtn").click(); }
});

fetch("/api/queue").then(r => r.json()).then(d => {
  items = d.items; labels = d.labels || {};
  const firstTodo = items.findIndex(it => !labels[it.item_id]);
  loadItem(firstTodo >= 0 ? firstTodo : 0);
  requestAnimationFrame(tick);
});
</script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args()
    data_dir = Path(__file__).resolve().parents[3] / "data"
    app = create_labeler_app(data_dir)
    print(f"Blind spin labeler listening on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
