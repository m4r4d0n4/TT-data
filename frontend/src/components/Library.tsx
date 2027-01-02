import { useEffect, useState } from "react";
import { api, type CoachPlan, type MatchReport } from "../api/client";
import type { MatchSegment, SourceVideo } from "../api/types";
import { language, t } from "../i18n";
import { fmtTime } from "../util/time";
import { splitTitle } from "../util/title";
import { ImportForm } from "./ImportForm";
import { BallTrendsCard } from "./BallTrends";

interface Props {
  sources: SourceVideo[];
  matches: MatchSegment[];
  loaded: boolean;
  onOpen: (kind: "source" | "match", id: string) => void;
  onOpenPlan: () => void;
  onDemoLoaded: (matchId: string) => void;
  onCreated: (sourceId: string, jobId: string) => void;
}

function MatchCard({ match, onOpen }: { match: MatchSegment; onOpen: () => void }) {
  const [report, setReport] = useState<MatchReport>();
  const ready = match.status === "ready", prepared = ready && !!match.calibration;
  useEffect(() => {
    // Without an analysis there is no result to show yet.
    if (prepared) api.report(match.id).then(setReport, () => undefined);
  }, [match.id, prepared]);
  const { name, date } = splitTitle(match.name);
  const sets = report?.confirmed ? report.games : [];
  const mine = sets.filter(([a, b]) => a > b).length;
  const state = match.status === "failed" ? "No se pudo preparar" : !ready ? "Preparando…" : !prepared ? "Falta confirmar la mesa" : "";
  const isDemo = match.id === "demo-match";
  return <li><button className="match-card" onClick={onOpen}>
    <span className="thumb">{ready && <img loading="lazy" alt=""
      src={api.matchFrameUrl(match.id, match.calibration?.frame_time_sec ?? match.duration_sec / 2, 640)}/>}</span>
    <span className="name">{name}{isDemo && <span className="demo-pill">Demo</span>}</span>
    <span className="muted small">{[date, fmtTime(match.duration_sec), state && t(state)].filter(Boolean).join(" · ")}</span>
    {sets.length > 0 && <span className="result"><strong>{mine}–{sets.length - mine}</strong>{" "}
      <span className="muted small">{sets.map(([a, b]) => `${a}–${b}`).join("  ")}</span></span>}
  </button></li>;
}

/** First page: the matches, and how to add another one. */
export function Library({ sources, matches, loaded, onOpen, onOpenPlan, onDemoLoaded, onCreated }: Props) {
  const [adding, setAdding] = useState(false);
  const [demoBusy, setDemoBusy] = useState(false);
  const [demoError, setDemoError] = useState("");
  const [plan, setPlan] = useState<CoachPlan | null>(null);
  const readyCount = matches.filter(m => m.status === "ready" && m.calibration).length;
  const hasDemo = matches.some(m => m.id === "demo-match");

  useEffect(() => {
    if (!readyCount) return;
    let current = true;
    api.coachPlan(language).then(
      p => { if (current) setPlan(p); },
      () => {},
    );
    return () => { current = false; };
  }, [readyCount]);

  async function loadDemo() {
    if (demoBusy) return;
    setDemoBusy(true);
    setDemoError("");
    try {
      const demo = await api.createDemo();
      onDemoLoaded(demo.id);
    } catch {
      setDemoError("No se pudo preparar el partido de demo");
    } finally {
      setDemoBusy(false);
    }
  }

  const empty = loaded && !sources.length && !matches.length;
  const used = new Set(matches.map(m => m.source_id));
  const waiting = sources.filter(s => !used.has(s.id)), others = sources.filter(s => used.has(s.id));
  const videos = (list: SourceVideo[]) => <ul className="videos">{list.map(s =>
    <li key={s.id}><button onClick={() => onOpen("source", s.id)}>
      <span className="name">{splitTitle(s.title).name}</span>
      <span className="muted small">{s.proxy_ready ? fmtTime(s.duration_sec) : s.proxy_status === "failed" ? "No se pudo preparar" : "Preparando…"}</span>
    </button></li>)}</ul>;
  return <section className="library">
    <header className="view-header">
      <h1>{empty ? "Analiza tu primer partido" : "Mis partidos"}</h1>
      {loaded && !empty && <div className="header-actions">
        {!hasDemo && <button type="button" disabled={demoBusy} onClick={() => void loadDemo()}>
          {demoBusy ? "Cargando demo…" : "Probar demo"}
        </button>}
        <button className={adding ? "" : "primary"} aria-expanded={adding}
          onClick={() => setAdding(!adding)}>{adding ? "Cancelar" : "Añadir partido"}</button>
      </div>}
    </header>
    {demoError && <p className="error" role="alert">{demoError}</p>}
    {(adding || empty) && <ImportForm onCreated={onCreated}/>}
    {empty && (
      <section className="demo-card">
        <div>
          <strong>¿Quieres probarlo primero?</strong>
          <p className="muted small">Carga un partido de ejemplo completo con estadísticas, 3D y PDF en segundos.</p>
        </div>
        <button type="button" disabled={demoBusy} onClick={() => void loadDemo()}>
          {demoBusy ? "Cargando demo…" : "Cargar partido de demo"}
        </button>
      </section>
    )}
    {readyCount > 0 && (
      <button type="button" className="coach-banner" onClick={onOpenPlan}>
        <span className="coach-banner-left">
          <span className="coach-banner-dot" aria-hidden="true" />
          <strong>Plan de entrenamiento</strong>
          {plan && plan.drills.length > 0 ? (
            <span className="muted small">
              {`${plan.drills.length} ejercicios · ${plan.total_sessions} sesiones registradas`}
            </span>
          ) : (
            <span className="muted small">Ejercicios personalizados con tus partidos</span>
          )}
        </span>
        <span className="coach-banner-cta">Abrir plan →</span>
      </button>
    )}
    <ul className="matches">{[...matches].sort((a, b) => Number(a.status === "failed") - Number(b.status === "failed")).map(m =>
      <MatchCard key={m.id} match={m} onOpen={() => onOpen("match", m.id)}/>)}</ul>
    <BallTrendsCard
      matchCount={matches.filter(m => m.status === "ready" && m.calibration).length}
      onOpenMatch={id => onOpen("match", id)}
    />
    {waiting.length > 0 && <><h2>Vídeos por preparar</h2>{videos(waiting)}</>}
    {others.length > 0 && <details><summary>Vídeos originales</summary>{videos(others)}</details>}
  </section>;
}
