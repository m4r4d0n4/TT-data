import { useState } from "react";
import { api, type Pose } from "../api/client";
import { fmtTime } from "../util/time";

const bones = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
const strokes = ["Derecha", "Revés", "Saque", "Sin identificar"];
const outcomes = ["Red", "Fuera", "No llegué", "Otro fallo", "Punto ganado"];
type Entry = { time: number; stroke: string; outcome: string; pose?: Pose };
const degrees = (v: number | null) => v == null ? "—" : v + "°";

function angles(p: Pose) {
  return `Codo dominante ${degrees(p.elbow)} · Rodilla izquierda ${degrees(p.leftKnee)} · Derecha ${degrees(p.rightKnee)}`;
}

export function Tactics({id, pause, replay}: {
  id: string; pause: () => number; replay: (time: number) => void;
}) {
  const key = "tt-data:points:" + id;
  const [entries, setEntries] = useState<Entry[]>(() => {
    try { return JSON.parse(localStorage.getItem(key) || "[]"); }
    catch { return []; }
  });
  const [time, setTime] = useState<number>();
  const [people, setPeople] = useState<Pose[]>([]);
  const [selected, select] = useState(-1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [stroke, setStroke] = useState(strokes[3]);
  const [outcome, setOutcome] = useState("");
  const [filter, setFilter] = useState("");
  const [cause, setCause] = useState("");
  const current = people[selected];

  async function capture() {
    const t = pause();
    setTime(t);
    setBusy(true);
    setPeople([]);
    select(-1);
    setError("");
    setStroke(strokes[3]);
    setOutcome("");
    try { setPeople(await api.pose(id, t)); }
    catch (e) { setError(String(e)); }
    finally { setBusy(false); }
  }

  function store(next: Entry[]) {
    try {
      localStorage.setItem(key, JSON.stringify(next));
      setEntries(next);
      setError("");
      setTime(undefined);
    } catch { setError("No se pudo guardar en este navegador."); }
  }

  const visible = entries.filter(e => (!filter || filter === e.stroke) && (!cause || cause === e.outcome));
  const losses = visible.filter(e => e.outcome !== "Punto ganado");
  return <section className="card">
    <h3>Postura y puntos</h3>
    <p>Busca el último golpe del punto. Congela la imagen, elige tu figura y anota el resultado desde tu perspectiva.</p>
    <button className="primary" disabled={busy} onClick={capture}>{busy ? "Detectando…" : "Analizar instante actual"}</button>
    {error && <p className="error">{error}</p>}
    {time !== undefined && <>
      <svg viewBox="0 0 960 540" style={{display:"block", width:"100%", margin:"12px 0"}}>
        <image href={api.matchFrameUrl(id,time,960)} width="960" height="540" preserveAspectRatio="none"/>
        {people.map(({joints},i) => {
          const anchor = joints[5] || joints[6] || joints.find(Boolean);
          return <g key={i} onClick={() => select(i)} style={{cursor:"pointer"}}>
            {bones.map(([a,b]) => {
              const u=joints[a], v=joints[b];
              return u && v && <line key={a+"-"+b} x1={960*u[0]} y1={540*u[1]}
                x2={960*v[0]} y2={540*v[1]} stroke={selected===i ? "#beff39" : "#00eaff"} strokeWidth={4}/>;
            })}
            {anchor && <text x={960*anchor[0]} y={540*anchor[1]} fontSize="24" fill="white"
              stroke="black" strokeWidth="3" paintOrder="stroke">{i+1}</text>}
          </g>;
        })}
      </svg>
      {people.map((_,i) => <button key={i} className={selected===i ? "primary" : ""}
        onClick={() => select(i)}>Figura {i+1}</button>)}
      <p>{current ? angles(current) : "Puedes anotar sin elegir figura."} · Ángulos 2D aproximados</p>
      <label>Golpe <select value={stroke} onChange={e => setStroke(e.target.value)}>
        {strokes.map(s => <option key={s} value={s}>{s}</option>)}</select></label>{" "}
      <label>Resultado <select value={outcome} onChange={e => setOutcome(e.target.value)}>
        <option value="">Elige…</option>
        {outcomes.map(s => <option key={s} value={s}>{s}</option>)}</select></label>{" "}
      <button disabled={!outcome || busy} onClick={() => store([
        ...entries.filter(e => e.time !== time), {time, stroke, outcome, pose: current}
      ].sort((a,b) => a.time-b.time))}>Guardar punto · {time.toFixed(2)} s</button>
    </>}
    <h3>Mis jugadas · {entries.length} anotadas en este navegador</h3>
    <select aria-label="Filtrar golpe" value={filter} onChange={e => setFilter(e.target.value)}>
      <option value="">Todos los golpes</option>
      {strokes.map(s => <option key={s} value={s}>{s}</option>)}</select>{" "}
    <select aria-label="Filtrar resultado" value={cause} onChange={e => setCause(e.target.value)}>
      <option value="">Todos los resultados</option>
      {outcomes.map(s => <option key={s} value={s}>{s}</option>)}</select>
    <p>{visible.length - losses.length} ganados · {losses.length} perdidos</p>
    {strokes.map(s => {
      const total = visible.filter(e => e.stroke===s).length;
      const lost = losses.filter(e => e.stroke===s).length;
      return total > 0 && <p key={s}>{s} · {lost} de {total} perdidos{" "}
        <meter value={lost} max={total}/></p>;
    })}
    {visible.map(e => <div key={e.time}>
      <button className="link" onClick={() => replay(e.time)}>
        ▶ {fmtTime(e.time)} · {e.stroke} · {e.outcome}
      </button>{" "}
      <button onClick={() => store(entries.filter(p => p !== e))}>Quitar anotación</button>
      {e.pose && <p className="muted">{angles(e.pose)}</p>}
    </div>)}
  </section>;
}
