import { useState } from "react";
import { api, type Bounce } from "../api/client";
import { fmtTime } from "../util/time";

export function BounceMap({id, time, seek}: {
  id: string; time: number; seek: (time: number) => void;
}) {
  const [results, setResults] = useState<Bounce[]>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [start, setStart] = useState(0);

  async function analyze() {
    setStart(time);
    setResults(undefined);
    setBusy(true);
    setError("");
    try {
      setResults(await api.bounces(id, time));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  return <section className="card">
    <h3>Posibles botes · mesa azul y bola blanca</h3>
    <p>Estimación experimental. Selecciona un punto para pausar el vídeo en ese instante.</p>
    <button disabled={busy} onClick={analyze}>
      {busy ? "Analizando…" : "Analizar hasta 30 s desde aquí"}
    </button>
    {error && <p className="error">{error}</p>}
    {results && <p>Desde {fmtTime(start)} · {results.length} candidatos</p>}
    {!!results?.length && <div style={{display:"flex", gap:20, marginTop:12}}>
      <svg width="155" height="278" viewBox="-1 -1 155 277" aria-label="Mesa vista desde arriba">
        <rect width="152.5" height="274" fill="#164a80" stroke="white"/>
        <path d="M76.25 0V274 M0 137H152.5" stroke="white"/>
        {results.map((b,i) => <g key={b.time} onClick={() => seek(b.time)} style={{cursor:"pointer"}}>
          <circle cx={b.x} cy={b.y} r="7" fill={Math.abs(time-b.time)<.2 ? "#afff66" : b.estimated ? "#ff96ff" : "#ffd067"}/>
          <text x={b.x} y={b.y+3} textAnchor="middle" fontSize="9" fill="#102030">{i+1}</text>
        </g>)}
      </svg>
      <div>{results.map((b,i) => <div key={b.time}>
        <button className="link" onClick={() => seek(b.time)}>
          {i+1} · {b.estimated && "Oculto · estimado · "}{b.time.toFixed(2)} s · {b.y < 137 ? "Lejos" : "Cerca"} · {Math.round(Math.abs(b.y-137))} cm de la red
        </button>
      </div>)}</div>
    </div>}
  </section>;
}
