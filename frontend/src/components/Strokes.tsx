import { useCallback, useEffect, useMemo, useState, type RefObject } from "react";
import { api, strokeNames, type Stroke, type StrokeKind } from "../api/client";
import { createPortal } from "react-dom";
import { useClip } from "../hooks/useClip";
import { fmtTime } from "../util/time";

const GOAL = 100;
const kinds: StrokeKind[] = ["forehand", "backhand", "serve"];
// Fixed shuffle: the review covers the whole match and keeps its order between visits.
const shuffle = (s: Stroke) => (s.time * 7919) % 1;
const agrees = (s: Stroke) => !!s.label && s.label.kind === s.kind && s.label.mine === s.mine;

export function Strokes({id, video}: { id: string; video: RefObject<HTMLMediaElement> }) {
  const [strokes, setStrokes] = useState<Stroke[]>();
  const [error, setError] = useState("");
  const [reviewing, setReviewing] = useState(false);
  const [skipped, setSkipped] = useState<number[]>([]);
  const [past, setPast] = useState<number[]>([]);
  const [mine, setMine] = useState<boolean>();
  const [saving, setSaving] = useState(false);
  const [slow, setSlow] = useState(true);

  const load = useCallback(() => {
    setError("");
    api.strokes(id).then(setStrokes).catch(e => setError(e.status === 409 ?
      "El partido todavía se está analizando." : "No se pudieron cargar los golpes."));
  }, [id]);
  useEffect(load, [load]);

  const order = useMemo(() => [...(strokes ?? [])].sort((a,b) => shuffle(a)-shuffle(b)), [strokes]);
  // Answers given by the assistant from the pictures do not measure anything.
  const done = strokes?.filter(s => s.label && !s.label.by) ?? [];
  const current = order.find(s => s.seen && s.counted && !s.label && !skipped.includes(s.time));
  const time = reviewing ? current?.time : undefined;

  // Repeat the stroke, stopping when the ball is hit, until it is answered.
  const phase = useClip(video, time === undefined ? undefined : {
    from: Math.max(0, time - 1.5), to: time + 1.2, hold: time, rate: slow ? .5 : 1,
  });
  useEffect(() => setMine(undefined), [time]);

  async function answer(kind: StrokeKind | "none") {
    if (!current) return;
    const label = { time: current.time, kind, mine: mine ?? current.mine };
    setSaving(true);
    setError("");
    try {
      await api.labelStroke(id, label);
      setStrokes(old => old?.map(s => s.time === label.time ? {...s, label} : s));
      setPast(old => [...old, label.time]);
    } catch { setError("No se pudo guardar. Prueba otra vez."); }
    finally { setSaving(false); }
  }

  if (!strokes) return <section className="card"><h3>Golpes</h3>
    {error ? <><p>{error}</p><button onClick={load}>Reintentar</button></> : <p className="muted">Cargando…</p>}
  </section>;

  // What the user said counts more than the guess.
  const final = strokes.filter(s => s.counted && s.label?.kind !== "none")
    .map(s => ({ kind: s.label?.kind ?? s.kind, mine: s.label?.mine ?? s.mine }));
  const count = (who: boolean, kind: StrokeKind | null) =>
    final.filter(s => s.mine === who && s.kind === kind).length;
  const unknown = final.filter(s => !s.kind).length;
  const who = mine ?? current?.mine;
  const end = current?.side === "near" ? "el jugador de cerca" : "el jugador del fondo";

  return <section className={reviewing ? "card strokes reviewing" : "card strokes"}>
    <h3>Golpes</h3>
    {!reviewing && <>
      <table><thead><tr><th/><th>Tú</th><th>Rival</th></tr></thead>
        <tbody>{kinds.filter(k => k !== "serve").map(k => <tr key={k}><th>{strokeNames[k]}</th>
          <td>{count(true,k)}</td><td>{count(false,k)}</td></tr>)}</tbody></table>
      {unknown > 0 && <p className="muted small">{unknown} golpes sin clasificar.</p>}
      <p className="muted small">Son estimaciones a partir del vídeo.</p>
    </>}
    {done.length > 0 && <p role="status">Has revisado <strong>{done.length}</strong> de {Math.min(GOAL,strokes.length)}.
      {done.length >= 10 && <> La app acertó <strong>{Math.round(100*done.filter(agrees).length/done.length)} %</strong>.</>}</p>}
    {!reviewing && strokes.some(s => s.label?.by) &&
      <p className="muted small">Otros {strokes.filter(s => s.label?.by).length} tienen revisión asistida por imagen.</p>}
    {!reviewing && !!strokes.length && <button onClick={() => {
      setReviewing(true);
      window.scrollTo(0,0);
    }}>{done.length ? "Seguir revisando" : "Revisar golpes"}</button>}
    {reviewing && current && <>
      {phase === "hold" && video.current?.parentElement && createPortal(
        <span className={current.head ? "hitter" : "hitter lost"} style={current.head ?
          {left: `${Math.min(92,Math.max(8,current.head[0]*100))}%`, top: `${Math.max(14,current.head[1]*100)}%`} : undefined}>
          {current.head ? "Este golpe ▼" : `Golpea ${end}`}</span>, video.current.parentElement)}
      <p>¿Qué golpe hace <strong>{end}</strong>? <span className="muted">{fmtTime(current.time)}</span></p>
      <p className="muted small">El vídeo se para justo cuando le da a la bola.</p>
      <div className="choices two" role="group" aria-label="Quién golpea">
        <button aria-pressed={who === true} onClick={() => setMine(true)}>Tú</button>
        <button aria-pressed={who === false} onClick={() => setMine(false)}>Rival</button>
      </div>
      <div className="choices" role="group" aria-label="Tipo de golpe">
        {kinds.map(k => <button key={k} disabled={saving} className={k === current.kind ? "guess" : ""}
          onClick={() => answer(k)}>{k === current.kind && "✓ "}{strokeNames[k]}</button>)}
      </div>
      <p className="muted small">El verde es lo que cree la app. Primero mira quién golpea y luego toca el golpe.</p>
      <label><input type="checkbox" checked={slow} onChange={e => setSlow(e.target.checked)}/> A cámara lenta</label>
      <div className="choices">
        <button disabled={saving} onClick={() => answer("none")}>No hay golpe</button>
        <button onClick={() => setSkipped(old => [...old,current.time])}>No lo sé</button>
        <button disabled={saving || !past.length} onClick={async () => {
          const last = past[past.length-1];
          setSaving(true);
          setError("");
          try {
            await api.unlabelStroke(id, last);
            setPast(old => old.slice(0,-1));
            setStrokes(old => old?.map(s => s.time === last ? {...s,label:null} : s));
          } catch { setError("No se pudo guardar. Prueba otra vez."); }
          finally { setSaving(false); }
        }}>↶ Deshacer</button>
      </div>
    </>}
    {reviewing && !current && <p>No quedan golpes por revisar.</p>}
    {reviewing && <button className="link" onClick={() => setReviewing(false)}>Terminar por ahora</button>}
    {error && <p className="error">{error}</p>}
  </section>;
}
