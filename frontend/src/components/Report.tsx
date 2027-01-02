import { useCallback, useEffect, useState, type RefObject } from "react";
import { ApiError, api, strokeNames, type MatchReport, type ReportRally, type Winner } from "../api/client";
import { t as translate } from "../i18n";
import { useClip } from "../hooks/useClip";
import { fmtTime } from "../util/time";
import { BallMap, Misses } from "./Shots";
import { Highlights } from "./Highlights";
import { Opening } from "./Opening";
import { ExportMatch } from "./ExportMatch";
import { SpinResponse } from "./SpinResponse";

const phases = [["start","Saque y resto"],["early","3.º y 4.º golpe"],["long","5 golpes o más"]] as const;
const FEW = 10;
// One green, from light (few) to dark (many), with the ink that reads on each step.
const ramp = [["#d3ede6","#14181c"],["#a0d8ca","#14181c"],["#5fb8a3","#14181c"],["#14806a","#fff"],["#0a5445","#fff"]];

type Clips = { title: string; times: number[]; ask: boolean };

function Row({name, rallies, play}: {
  name: string; rallies: ReportRally[]; play: (title: string, rallies: ReportRally[]) => void;
}) {
  const won = rallies.filter(r => r.winner === "me"), lost = rallies.filter(r => r.winner === "rival");
  const total = won.length + lost.length;
  return <div className="duel">
    <div>{name} <span className="muted small">{total ? `ganas ${won.length} de ${total}${total < FEW ? " · son pocos" : ""}` : "sin datos"}</span></div>
    <button disabled={!won.length} aria-label={`Ver los ${won.length} puntos ganados: ${name}`}
      onClick={() => play(`${name} · ganados`, won)}>{won.length}</button>
    <div className="duel-bar" aria-hidden="true">
      {won.length > 0 && <i className="won" style={{flexGrow: won.length}}/>}
      {lost.length > 0 && <i className="lost" style={{flexGrow: lost.length}}/>}
    </div>
    <button disabled={!lost.length} aria-label={`Ver los ${lost.length} puntos perdidos: ${name}`}
      onClick={() => play(`${name} · perdidos`, lost)}>{lost.length}</button>
  </div>;
}

function HeatMap({zones}: { zones: MatchReport["zones"] }) {
  const [mine, setMine] = useState(true);
  const [last, setLast] = useState(false);
  const cells = zones[mine ? (last ? "mine_won" : "mine") : (last ? "rival_lost" : "rival")];
  const total = cells.flat().reduce((a,b) => a+b, 0), top = Math.max(1, ...cells.flat());
  const rows = ["corta","media","larga"], columns = ["izquierda","centro","derecha"];
  return <>
    <h3>Dónde botan las bolas</h3>
    <div className="choices two" role="group" aria-label="De quién son las bolas">
      <button aria-pressed={mine} onClick={() => setMine(true)}>Tus bolas</button>
      <button aria-pressed={!mine} onClick={() => setMine(false)}>Bolas del rival</button>
    </div>
    <label><input type="checkbox" checked={last} onChange={e => setLast(e.target.checked)}/>{" "}
      {mine ? "Solo la última antes de ganar tú el punto" : "Solo la última antes de perder tú el punto"}</label>
    <svg className="heat" viewBox="0 0 306 250" role="img"
      aria-label={`${total} botes en la mesa ${mine ? "del rival" : "tuya"}`}>
      <text x="153" y="14" textAnchor="middle">{mine ? "Fondo del rival" : "Tu fondo"}</text>
      {[2,1,0].map((depth,line) => cells[depth].map((n,x) => {
        const [fill,ink] = n ? ramp[Math.min(ramp.length-1, Math.floor(n/top*ramp.length-1e-9))] : ["#f1f3f4","#626b75"];
        return <g key={depth+"-"+x}>
          <title>{`${rows[depth]}, ${columns[x]}: ${n} de ${total}`}</title>
          <rect x={2+x*101} y={22+line*66} width="99" height="64" rx="4" fill={fill}/>
          <text x={51.5+x*101} y={60+line*66} textAnchor="middle" className="count" style={{fill:ink}}>{n}</text>
        </g>;
      }))}
      <path d="M0 222H306" stroke="#14181c" strokeWidth="2"/>
      <text x="153" y="242" textAnchor="middle">Red</text>
    </svg>
    <p className="muted small">{total} botes. Izquierda y derecha, vistas por {mine ? "ti" : "tu rival"} al golpear.
      Más oscuro es más botes. No se cuentan los que la cámara no ve.</p>
  </>;
}

/** The points of the match: at a glance or, with ``detail``, by kind of point. */
export function Report({id, video, detail}: { id: string; video: RefObject<HTMLMediaElement>; detail: boolean }) {
  const [report, setReport] = useState<MatchReport>();
  const [error, setError] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [clips, setClips] = useState<Clips>();
  const [index, setIndex] = useState(0);
  const [saving, setSaving] = useState(false);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    let timer = 0, current = true;
    api.report(id).then(r => { if (current) { setReport(r); setWaiting(false); setError(""); } }).catch(e => {
      if (!current) return;
      if (e.status === 409) {
        setWaiting(true);
        timer = window.setTimeout(() => setAttempt(n => n+1), 5000);
      } else { setWaiting(false); setError("No se pudieron cargar los puntos."); }
    });
    return () => { current = false; window.clearTimeout(timer); };
  }, [id, attempt]);

  // The ball is still being followed: look again now and then.
  const following = report?.following;
  useEffect(() => {
    if (following == null) return;
    const timer = window.setTimeout(() => setAttempt(n => n+1), 10000);
    return () => window.clearTimeout(timer);
  }, [following, attempt]);

  const serve = clips?.times[index];
  const rally = report?.rallies.find(r => r.serve === serve);
  const from = rally?.start, end = rally?.end;
  const ask = !!clips?.ask, final = !clips || index >= clips.times.length-1;
  // While the user decides, stop before the next rally starts; otherwise go on to it.
  const next = report?.rallies.find(r => serve !== undefined && r.serve > serve)?.start ?? Infinity;
  useClip(video, from === undefined || end === undefined ? undefined : {
    from, to: ask ? Math.min(end + 1.5, Math.max(end, next)) : end + .5,
    stay: ask,
    onEnd: ask ? undefined : () => { if (!final) setIndex(n => n+1); },
  });

  const open = useCallback((title: string, rallies: ReportRally[], asking = false) => {
    setClips({title, times: rallies.map(r => r.serve), ask: asking});
    setIndex(0);
    setError("");
    window.scrollTo(0,0);
  }, []);

  async function save(change: Promise<MatchReport>) {
    setSaving(true);
    setError("");
    try { setReport(await change); return true; }
    catch { setError("No se pudo guardar. Prueba otra vez."); return false; }
    finally { setSaving(false); }
  }
  async function answer(winner: Winner) {
    if (serve === undefined) return;
    if (await save(api.setWinner(id, serve, winner)) && ask) setIndex(n => n+1);
  }
  async function exportClips() {
    if (!clips || !report) return;
    const segments = clips.times.flatMap(t => {
      const item = report.rallies.find(r => r.serve === t);
      return item ? [{ start_sec: item.start, end_sec: item.end + 0.5 }] : [];
    });
    if (!segments.length) return;
    setExporting(true);
    setError("");
    try {
      await api.downloadReel(id, translate(clips.title), segments);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "No se pudo descargar el vídeo.");
    } finally {
      setExporting(false);
    }
  }

  if (!report) return <section className="card"><h3>Puntos</h3>
    {error ? <><p>{error}</p><button onClick={() => { setError(""); setAttempt(n => n+1); }}>Reintentar</button></> :
      <p className="muted">{waiting ? "Se verá aquí en cuanto termine el análisis." : "Cargando…"}</p>}
  </section>;

  if (clips) return <section className="card report reviewing">
    {rally ? <>
      <p><strong>{clips.title}</strong> <span className="muted">{index+1} de {clips.times.length} · {fmtTime(rally.serve)}</span></p>
      <p>¿Quién gana el punto?{!rally.winner && rally.guess && <span className="muted">
        {" "}Por la bola, parece que {rally.guess === "me" ? "tú" : "el rival"}.</span>}</p>
      <div className="choices" role="group" aria-label="Quién gana el punto">
        {([["me","Tú"],["rival","Rival"],["none","No cuenta"]] as const).map(([w,name]) =>
          <button key={w} disabled={saving} aria-pressed={rally.winner === w} onClick={() => answer(w)}>{name}</button>)}
      </div>
      <div className="choices two">
        <button disabled={saving || !index} onClick={() => setIndex(index-1)}>‹ Anterior</button>
        <button disabled={saving || (final && !ask)} onClick={() => setIndex(index+1)}>{ask ? "No lo sé ›" : "Siguiente ›"}</button>
      </div>
    </> : <p>Ya está, no quedan más jugadas en esta lista.</p>}
    <div className="reel-actions">
      <button className={rally ? "link" : "primary"} onClick={() => setClips(undefined)}>Volver a los números</button>
      {!ask && clips.times.length > 0 && (
        <button type="button" disabled={exporting} onClick={exportClips}>
          {exporting ? "Preparando vídeo…" : `Descargar vídeo (${clips.times.length})`}
        </button>
      )}
    </div>
    {error && <p className="error">{error}</p>}
  </section>;

  const played = report.rallies.filter(r => r.winner !== "none");
  const known = played.filter(r => r.winner), unknown = played.filter(r => !r.winner);
  const doubts = report.rallies.filter(r => r.source === "doubt");
  const sets = [...new Set(played.map(r => r.set))];
  const flip = () => save(api.setBoardSide(id, report.left === "far" ? "near" : "far"));
  const result = report.games.map(([a,b]) => `${a}–${b}`).join(" · ");
  const row = (name: string, rallies: ReportRally[]) => <Row key={name} name={name} rallies={rallies} play={open}/>;
  const figure = (name: string, rallies: ReportRally[]) => rallies.length > 0 && <div>
    <strong>{rallies.filter(r => r.winner === "me").length}</strong><span> de {rallies.length}</span>
    <div className="muted small">{name}</div>
  </div>;
  const noServer = known.filter(r => r.serving === null).length;
  const noLength = known.filter(r => !r.phase).length;

  return <section className="card report">
    {report.games.length > 0 && !report.confirmed && <div className="ask">
      <p>¿Quedasteis más o menos así? <strong>Tú – Rival: {result}</strong></p>
      <p className="muted small">Sale de leer el marcador. El último punto de cada set se deduce.</p>
      <div className="choices two">
        <button disabled={saving} onClick={() => save(api.setBoardSide(id, report.left))}>Sí</button>
        <button disabled={saving} onClick={flip}>No, al revés</button>
      </div>
    </div>}
    {report.games.length > 0 && report.confirmed && <p>Sets, tú – rival: <strong>{result}</strong>{" "}
      {detail && <button className="link" disabled={saving} onClick={flip}>Está al revés</button>}</p>}
    {!detail && known.length > 0 && <div className="figures">
      {figure("Puntos ganados", known)}
      {figure("Cuando sacas tú", known.filter(r => r.serving === true))}
      {figure("Cuando saca el rival", known.filter(r => r.serving === false))}
    </div>}
    {!detail && <Highlights report={report} play={open}/>}
    {!detail && <Opening report={report} detail={false} play={open}/>}
    {!detail && <ExportMatch id={id} report={report} play={open}/>}
    {!!unknown.length && <>
      <p>{known.length ? <>Se sabe quién gana <strong>{known.length}</strong> de {played.length} jugadas.</> :
        <>En este partido no se lee el marcador. Di quién gana cada jugada y saldrán los números.</>}</p>
      <button onClick={() => open("Completar", unknown, true)}>
        Completar {unknown.length === 1 ? "la que falta" : `las ${unknown.length} que faltan`}</button>
    </>}
    {!!doubts.length && <p className="muted small">He apartado {doubts.length} {doubts.length === 1 ? "clip que no parece un punto" : "clips que no parecen puntos"}:
      {" "}calentamiento, bolas devueltas… <button className="link" onClick={() => open("Apartados", doubts)}>Revisar</button></p>}
    {detail && known.length > 0 && <>
      <p className="legend"><span><i className="won"/>Ganas tú</span><span><i className="lost"/>Gana el rival</span></p>
      <p className="muted small">Toca un número para ver esas jugadas seguidas.</p>
      {row("Todos", known)}
      <h4>Según cuánto dura el punto</h4>
      {phases.map(([key,name]) => row(name, known.filter(r => r.phase === key)))}
      <h4>Según quién saca</h4>
      {row("Sacas tú", known.filter(r => r.serving === true))}
      {row("Saca el rival", known.filter(r => r.serving === false))}
      <Opening report={report} detail={true} play={open}/>
      <h4>Según tu último golpe del punto</h4>
      {(["forehand","backhand","serve"] as const).map(k => row(strokeNames[k], known.filter(r => r.last === k)))}
      {sets.length > 1 && <><h4>Por set</h4>{sets.map(s => row(`Set ${s}`, known.filter(r => r.set === s)))}</>}
      <p className="muted small">Quién saca se deduce de los turnos de saque. Los golpes son estimaciones: puede haber alguna jugada en la fila de al lado.
        {noServer > 0 && ` En ${noServer} no se sabe quién saca.`}
        {noLength > 0 && ` En ${noLength} no se sabe cuánto dura.`}</p>
    </>}
    {!detail && (report.shots ? <>
      <SpinResponse report={report} play={open}/>
      <BallMap report={report} shots={report.shots} play={open}/>
      <Misses report={report} shots={report.shots} play={open}/>
    </> : <>
      {report.following !== null && <p className="muted">Siguiendo la bola en todas las jugadas
        ({Math.round(100*report.following)} %). Al acabar verás dónde bota cada una y cuáles fallas más.</p>}
      <HeatMap zones={report.zones}/>
    </>)}
    {error && <p className="error">{error}</p>}
  </section>;
}
