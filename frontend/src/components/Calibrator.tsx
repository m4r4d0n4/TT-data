import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  BBox,
  CalibrationConfig,
  CalibrationResult,
  Handedness,
  MatchSegment,
  Point2D,
  TableSide,
} from "../api/types";
import { fmtTime } from "../util/time";
import { BoxOverlay } from "./BoxOverlay";

type Mode = "table" | "net" | "scoreboard" | "player";

const MODE_INFO: Record<Mode, { label: string; max: number; help: string; color: string }> = {
  table: {
    label: "Mesa",
    max: 4,
    help:
      "Toca primero la esquina del fondo a la izquierda y después las otras tres. Solo la mesa es obligatoria.",
    color: "#4ade80",
  },
  net: {
    label: "Red",
    max: 2,
    help: "Toca donde la red cruza cada borde largo de la mesa.",
    color: "#facc15",
  },
  scoreboard: {
    label: "Marcador",
    max: 4,
    help: "Toca las cuatro esquinas de las dos tarjetas de puntos juntas.",
    color: "#60a5fa",
  },
  player: {
    label: "Jugador",
    max: 0,
    help: "Arrastra una caja alrededor del jugador en esta imagen.",
    color: "#f472b6",
  },
};

/** Same rule as the backend: clockwise on screen, starting at the first click (far left). */
function clockwiseFromFirst(pts: Point2D[]): Point2D[] {
  const cx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
  const cy = pts.reduce((a, p) => a + p.y, 0) / pts.length;
  const sorted = pts
    .map((p, i) => ({ p, i, a: Math.atan2(p.y - cy, p.x - cx) }))
    .sort((u, v) => u.a - v.a);
  const k = sorted.findIndex((e) => e.i === 0);
  return [...sorted.slice(k), ...sorted.slice(0, k)].map((e) => e.p);
}

interface Props {
  match: MatchSegment;
  frameTime: number;
  onSaved: () => void;
}

export function Calibrator({ match, frameTime, onSaved }: Props) {
  const [zoom, setZoom] = useState(1);
  const viewport = useRef<HTMLDivElement>(null);
  const saved = match.calibration;
  const [time, setTime] = useState(saved?.frame_time_sec ?? frameTime);
  const [mode, setMode] = useState<Mode>("table");
  const [table, setTable] = useState<Point2D[]>(saved?.table_corners ?? []);
  const [net, setNet] = useState<Point2D[]>(saved?.net_posts ?? []);
  const [board, setBoard] = useState<Point2D[]>(saved?.scoreboard_corners ?? []);
  const [playerBox, setPlayerBox] = useState<BBox | null>(saved?.player_reference_bbox ?? null);
  const [boardLeft, setBoardLeft] = useState<TableSide>(saved?.scoreboard_left_side ?? "far");
  const [playerSide, setPlayerSide] = useState<TableSide>(saved?.player_initial_side ?? "near");
  const [detectedSide, setDetectedSide] = useState<TableSide | null>(null);
  const sideTouched = useRef(false);
  const [hand, setHand] = useState<Handedness>(saved?.player_handedness ?? match.handedness);
  const [previews, setPreviews] = useState<Record<string, string | null>>({});
  const previewsRef = useRef<Record<string, string | null>>({});
  previewsRef.current = previews;
  useEffect(() => () => {
    Object.values(previewsRef.current).forEach((u) => u && URL.revokeObjectURL(u));
  }, []);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [result, setResult] = useState<CalibrationResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  // A table never marked before is looked for, and then the user only has to say yes.
  const [search, setSearch] = useState<"looking" | "found" | "manual">(saved ? "manual" : "looking");
  useEffect(() => {
    if (search !== "looking") return;
    let current = true;
    const points = (list: [number, number][]) => list.map(([x, y]) => ({ x, y }));
    api.findTable(match.id).then(({ found, player_side }) => {
      if (!current) return;
      if (found) {
        setTable(points(found.corners));
        setNet(points(found.posts));
      }
      if (!sideTouched.current && (player_side === "near" || player_side === "far")) {
        setPlayerSide(player_side);
        setDetectedSide(player_side);
      }
      setSearch(found ? "found" : "manual");
    }, () => { if (current) setSearch("manual"); });
    return () => { current = false; };
  }, [match.id, search]);
  const byHand = search === "manual";
  const dragRef = useRef<{ set: Mode; index: number } | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);

  const points: Record<Exclude<Mode, "player">, [Point2D[], (p: Point2D[]) => void]> = {
    table: [table, setTable],
    net: [net, setNet],
    scoreboard: [board, setBoard],
  };

  const config = (): CalibrationConfig => ({
    frame_time_sec: time,
    table_corners: table,
    net_posts: net.length === 2 ? net : null,
    scoreboard_corners: board.length === 4 ? board : null,
    scoreboard_left_side: boardLeft,
    player_initial_side: playerSide,
    player_handedness: hand,
    player_reference_bbox: playerBox,
  });

  // Live rectified previews (debounced).
  useEffect(() => {
    if (table.length !== 4 && board.length !== 4) return;
    const handle = window.setTimeout(async () => {
      const cfg = config();
      const next: Record<string, string | null> = {};
      setPreviewError(null);
      try {
        if (table.length === 4) {
          next.table = await api.calibrationPreview(match.id, cfg, "table");
          next.overlay = await api.calibrationPreview(match.id, cfg, "overlay");
        }
        if (board.length === 4) next.scoreboard = await api.calibrationPreview(match.id, cfg, "scoreboard");
      } catch (e) {
        setPreviewError(String(e));
      }
      setPreviews((old) => {
        Object.values(old).forEach((u) => u && URL.revokeObjectURL(u));
        return next;
      });
    }, 300);
    return () => window.clearTimeout(handle);
  }, [table, board, time, match.id]);

  const toNorm = (e: React.MouseEvent): Point2D => {
    const r = stageRef.current!.getBoundingClientRect();
    return {
      x: Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)),
      y: Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)),
    };
  };

  const placePoint = (e: React.MouseEvent) => {
    if (!byHand || mode === "player" || (e.target as Element).closest(".handle")) return;
    const [pts, setPts] = points[mode];
    const p = toNorm(e);
    if (pts.length < MODE_INFO[mode].max) {
      const next = [...pts, p];
      setPts(mode === "table" && next.length === 4 ? clockwiseFromFirst(next) : next);
      setResult(null);
    }
  };

  const onMove = (e: React.PointerEvent) => {
    const drag = dragRef.current;
    if (!drag || drag.set === "player") return;
    const [pts, setPts] = points[drag.set];
    const p = toNorm(e);
    setPts(pts.map((q, i) => (i === drag.index ? p : q)));
    setResult(null);
  };

  const save = async () => {
    setError(null);
    try {
      const res = await api.saveCalibration(match.id, config());
      setResult(res);
      setTable(res.table_corners_ordered);
      onSaved();
    } catch (e) {
      setError(String(e));
    }
  };

  const tableLabels = ["lejana izq.", "lejana der.", "cercana der.", "cercana izq."];
  const playerEnd =
    table.length === 4
      ? playerSide === "far"
        ? { x: (table[0].x + table[1].x) / 2, y: (table[0].y + table[1].y) / 2 }
        : { x: (table[2].x + table[3].x) / 2, y: (table[2].y + table[3].y) / 2 }
      : null;

  return (
    <section className="card calibrator">
      {search === "looking" && <p role="status">Buscando la mesa… Son unos segundos.{" "}
        <button className="link" onClick={() => setSearch("manual")}>Marcarla yo</button></p>}
      {search === "found" && <>
        <h3>¿Está bien marcada la mesa?</h3>
        <p className="muted">La línea verde tiene que seguir el borde, y la amarilla, la red.</p>
      </>}
      {byHand && <><h3>Marca las cuatro esquinas</h3>
      <div className="row">
        <span>
          Imagen: <strong>{fmtTime(time)}</strong>
        </span>
        <button onClick={() => setTime(frameTime)} disabled={Math.abs(frameTime - time) < 0.05}>
          Usar la imagen actual ({fmtTime(frameTime)})
        </button>
        <span className="muted small">Elige una imagen sin jugadores tapando las esquinas.</span>
      </div>
      <div className="row modes">
        {(Object.keys(MODE_INFO) as Mode[]).map((m) => {
          const count =
            m === "player" ? (playerBox ? 1 : 0) : points[m as Exclude<Mode, "player">][0].length;
          const max = m === "player" ? 1 : MODE_INFO[m].max;
          return (
            <button
              key={m}
              className={mode === m ? "toggle on" : "toggle"}
              aria-pressed={mode === m}
              onClick={() => { setMode(m); setZoom(1); }}
            >
              {MODE_INFO[m].label} {count}/{max}
            </button>
          );
        })}
        {mode === "table" && table.length === 4 && (
          <button
            title="Cambia qué borde es el fondo lejano (útil con cámara lateral)"
            onClick={() => {
              setTable([table[1], table[2], table[3], table[0]]);
              setDetectedSide(null);
              setResult(null);
            }}
          >
            ↻ Girar
          </button>
        )}
        <button
          onClick={() => {
            if (mode === "player") setPlayerBox(null);
            else points[mode][1]([]);
            setResult(null);
          }}
        >
          {mode === "player" ? "Borrar caja" : "Borrar puntos"}
        </button>
      </div>
      <p className="muted small">{MODE_INFO[mode].help} Arrastra un punto para ajustarlo.</p>
      </>}

      {byHand && mode !== "player" && <div className="row">
        <span>Ampliar</span>
        {[1, 3, 8].map(n => <button key={n} aria-pressed={zoom === n}
          onClick={() => {
            const box = viewport.current!;
            const x = (box.scrollLeft + box.clientWidth / 2) / box.scrollWidth;
            const y = (box.scrollTop + box.clientHeight / 2) / box.scrollHeight;
            setZoom(n);
            requestAnimationFrame(() => box.scrollTo(x * box.scrollWidth - box.clientWidth / 2,
              y * box.scrollHeight - box.clientHeight / 2));
          }}>{n}×</button>)}
      </div>}
      <div ref={viewport} className="zoom-window">
      <div
        style={{width: zoom * 100 + "%"}}
        ref={stageRef}
        className={`media stage ${byHand && mode !== "player" ? "crosshair" : ""}`}
        onClick={placePoint}
        onPointerMove={onMove}
        onPointerCancel={() => (dragRef.current = null)}
        onPointerUp={() => (dragRef.current = null)}
        onPointerLeave={() => (dragRef.current = null)}
      >
        <img src={api.matchFrameUrl(match.id, time, 1600)} alt="frame" draggable={false} />
        <svg className="shapes" viewBox="0 0 1 1" preserveAspectRatio="none">
          {(["table", "scoreboard"] as const).map(
            (set) =>
              points[set][0].length > 1 && (
                <polygon
                  key={set}
                  points={points[set][0].map((p) => `${p.x},${p.y}`).join(" ")}
                  fill="none"
                  stroke={MODE_INFO[set].color}
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                />
              ),
          )}
          {net.length === 2 && (
            <line
              x1={net[0].x}
              y1={net[0].y}
              x2={net[1].x}
              y2={net[1].y}
              stroke={MODE_INFO.net.color}
              strokeWidth={2}
              vectorEffect="non-scaling-stroke"
            />
          )}
        </svg>
        {(["table", "net", "scoreboard"] as const).map((set) =>
          byHand && mode === set && points[set][0].map((p, i) => (
            <div
              key={`${set}-${i}`}
              className="handle"
              style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%`, background: MODE_INFO[set].color }}
              title={set === "table" ? tableLabels[i] : `${set} ${i + 1}`}
              onPointerDown={(e) => {
                e.stopPropagation();
                (e.target as Element).setPointerCapture?.(e.pointerId);
                dragRef.current = { set, index: i };
              }}
            >
              {set === "table" && <span className="handle-label">{tableLabels[i]}</span>}
            </div>
          )),
        )}
        {playerEnd && (
          <button
            type="button"
            className="side-badge"
            style={{ left: `${playerEnd.x * 100}%`, top: `${playerEnd.y * 100}%` }}
            title="Pulsa para cambiar tu lado inicial"
            onClick={(e) => {
              e.stopPropagation();
              sideTouched.current = true;
              setPlayerSide(playerSide === "near" ? "far" : "near");
            }}
          >
            Tú (inicio)
          </button>
        )}
        {(mode === "player" || playerBox) && (
          <BoxOverlay
            boxes={playerBox ? [{ bbox: playerBox, kind: "selected", label: "jugador" }] : []}
            onPick={mode === "player" ? (b) => setPlayerBox(b) : undefined}
          />
        )}
      </div></div>

      <div className="row">
        <label>
          Al empezar, estás{" "}
          <select
            value={playerSide}
            onChange={(e) => {
              sideTouched.current = true;
              setPlayerSide(e.target.value as TableSide);
            }}
          >
            <option value="near">cerca de la cámara</option>
            <option value="far">al fondo</option>
          </select>
          {detectedSide && detectedSide === playerSide && (
            <>{" "}<span className="muted small">(detectado)</span></>
          )}
        </label>
        <label>
          Eres{" "}
          <select value={hand} onChange={(e) => setHand(e.target.value as Handedness)}>
            <option value="right">diestro</option>
            <option value="left">zurdo</option>
          </select>
        </label>
        {board.length === 4 && <label>
          La mitad izquierda del marcador es del lado{" "}
          <select value={boardLeft} onChange={(e) => setBoardLeft(e.target.value as TableSide)}>
            <option value="far">lejano</option>
            <option value="near">cercano</option>
          </select>
        </label>}
        <button className="primary" disabled={table.length !== 4} onClick={save}>
          {byHand ? "Guardar y analizar" : "Sí, analizar"}
        </button>
        {search === "found" && <>
          <button onClick={() => setSearch("manual")}>Corregir</button>
          <button onClick={() => { setMode("scoreboard"); setSearch("manual"); }}>Marcar también el marcador</button>
          <span className="muted small">Con el marcador se sabe quién gana cada punto. Puedes hacerlo luego, en Ajustes.</span>
        </>}
      </div>
      {result && (
        <p className="ok">
          Guardada. Comprueba en la vista cenital que la red divide la mesa en dos mitades iguales y la línea central queda centrada.
        </p>
      )}
      {error && <p className="error">{error}</p>}
      {previewError && <p className="error">{previewError}</p>}

      {byHand && <div className="previews">
        {previews.overlay && (
          <figure>
            <img src={previews.overlay} alt="rejilla proyectada" />
            <figcaption>Zonas ITTF proyectadas sobre la imagen</figcaption>
          </figure>
        )}
        {previews.table && (
          <figure className="topdown">
            <img src={previews.table} alt="mesa rectificada" />
            <figcaption>Vista cenital (lado lejano arriba)</figcaption>
          </figure>
        )}
        {previews.scoreboard && (
          <figure>
            <img src={previews.scoreboard} alt="marcador rectificado" />
            <figcaption>Marcador enderezado</figcaption>
          </figure>
        )}
      </div>}
    </section>
  );
}
