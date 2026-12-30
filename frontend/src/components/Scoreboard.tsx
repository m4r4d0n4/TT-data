import { useState } from "react";
import { api, type ScoreEvent } from "../api/client";
import { fmtTime } from "../util/time";

const labels = { initial: "Inicio", point: "Punto", review: "Revisar", reset: "Nuevo set" };

export function Scoreboard({ id, seek }: { id: string; seek: (time: number) => void }) {
  const [events, setEvents] = useState<ScoreEvent[]>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function scan() {
    setBusy(true);
    setError("");
    setEvents(undefined);
    try {
      setEvents(await api.scoreboard(id));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }
  return <section className="card">
    <h3>Marcador · lectura experimental</h3>
    <p>Encuadra solo las dos tarjetas de puntos. Las cifras siguen el orden de pantalla.
      Pulsa una lectura para ver los cinco segundos anteriores al cambio.</p>
    <button disabled={busy} onClick={scan}>{busy ? "Leyendo vídeo…" : "Leer marcador"}</button>
    {error && <p className="error">{error}</p>}
    {events?.length === 0 && <p>Sin lecturas estables. Ajusta las esquinas del marcador.</p>}
    {events?.map(e => <div key={e.time}>
      <button className="link" onClick={() => seek(Math.max(0, e.time - 5))}>
        {fmtTime(e.time)} · {e.left} – {e.right}
      </button>{" "}
      {labels[e.kind]} {e.finished && e.kind !== "review" && "· posible fin de set"}
    </div>)}
  </section>;
}
