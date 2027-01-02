import { t as translate } from "../i18n";
import { api } from "../api/client";
import { Report } from "./Report";
import { Strokes } from "./Strokes";
import { Tactics } from "./Tactics";
import { BounceMap } from "./BounceMap";
import { lazy, Suspense, useRef, useState } from "react";
import { LivePlayer } from "./LivePlayer";
import type { MatchSegment } from "../api/types";
import { useJob } from "../hooks/useJob";
import { fmtTime } from "../util/time";
import { splitTitle } from "../util/title";
import { Calibrator } from "./Calibrator";
import { Scoreboard } from "./Scoreboard";
import { JobBar } from "./JobBar";

// The 3D library is heavy, so it is only downloaded when needed.
const Rallies3D = lazy(() => import("./Rallies3D").then(m => ({ default: m.Rallies3D })));

const tabs = ["Resumen", "Puntos", "3D", "Ajustes"] as const;
type Tab = (typeof tabs)[number];

interface Props {
  match: MatchSegment;
  jobId: string | null;
  hasSource?: boolean;
  onChanged: () => void;
  onDeleted: () => void;
  onOpenSource: (id: string) => void;
}

export function MatchView({ match, jobId, hasSource = true, onChanged, onDeleted, onOpenSource }: Props) {
  const [tab, setTab] = useState<Tab>(match.calibration ? "Resumen" : "Ajustes");
  const videoRef = useRef<HTMLMediaElement>(null);
  const [nameError, setNameError] = useState(false);
  const [gapsError, setGapsError] = useState(false);
  const [savingGaps, setSavingGaps] = useState(false);
  const [t, setT] = useState(0);
  const job = useJob(match.status === "extracting" ? jobId : null, () => onChanged());

  const { name, date } = splitTitle(match.name);
  const seek = (time: number) => { if (videoRef.current) videoRef.current.currentTime = time; };
  const remove = async () => {
    if (!confirm(translate("¿Borrar este partido y su vídeo?"))) return;
    await api.deleteMatch(match.id);
    onDeleted();
  };
  // Another table or scoreboard means another analysis.
  const version = match.id + JSON.stringify(match.calibration);

  return (
    <div className={tab === "3D" ? "match-view compare" : "match-view"}>
      <header className="view-header">
        <div>
          <h1>{name}</h1>
          <div className="muted small">{[date, fmtTime(match.duration_sec)].filter(Boolean).join(" · ")}</div>
        </div>
        {match.status !== "ready" && <button className="danger" onClick={remove}>Borrar</button>}
      </header>

      {match.status === "extracting" && (
        <section className="card">
          <h3>Preparando el vídeo…</h3>
          {job ? <JobBar job={job} /> : <p className="muted">Puedes cerrar la página: sigue solo.</p>}
        </section>
      )}
      {match.status === "failed" && <p className="error">No se pudo preparar el partido: {match.error}</p>}
      {match.status === "ready" && (
        <>
          <LivePlayer match={match} video={videoRef} onTime={setT} />
          <nav className="tabs">
            {tabs.map(label => <button key={label} aria-pressed={label === tab} onClick={() => setTab(label)}>{label}</button>)}
          </nav>
          {!match.calibration && tab !== "Ajustes" && <section className="card">
            <p>Falta confirmar dónde está la mesa. Es un momento, y después el análisis va solo.</p>
            <button className="primary" onClick={() => setTab("Ajustes")}>Ver la mesa</button>
          </section>}
          {match.calibration && <div className="tab" hidden={tab !== "Resumen" && tab !== "Puntos"}>
            <Report key={version} id={match.id} video={videoRef} detail={tab === "Puntos"}/>
            {tab === "Resumen" && <Strokes key={match.id} id={match.id} video={videoRef}/>}
          </div>}
          {tab === "3D" && match.calibration && <Suspense fallback={<p>Cargando 3D…</p>}>
            <Rallies3D key={match.id} id={match.id} video={videoRef} gaps={match.scenes_gaps ?? true}/>
          </Suspense>}
          <div className="settings" hidden={tab !== "Ajustes"}>
            <details open={!match.calibration}><summary>Mesa y marcador</summary>
              <Calibrator key={match.id} match={match} frameTime={t}
                onSaved={() => { onChanged(); setTab("Resumen"); window.scrollTo(0, 0); }} />
            </details>
            <details><summary>Nombre</summary>
              <form className="row" onSubmit={async e => {
                e.preventDefault();
                const next = String(new FormData(e.currentTarget).get("name")).trim();
                if (!next) return;
                setNameError(false);
                try { await api.renameMatch(match.id, next); onChanged(); }
                catch { setNameError(true); }
              }}>
                <input name="name" aria-label="Nombre del partido" key={match.name} defaultValue={match.name} maxLength={120}/>
                <button>Guardar</button>
              </form>
              {nameError && <p className="error">No se pudo guardar. Prueba otra vez.</p>}
              <p className="muted small">Por ejemplo, el nombre de tu rival.</p>
            </details>
            <details><summary>3D</summary>
              <label>
                <input
                  type="checkbox"
                  disabled={savingGaps}
                  checked={match.scenes_gaps ?? true}
                  onChange={async (e) => {
                    const next = e.target.checked;
                    setSavingGaps(true);
                    setGapsError(false);
                    try {
                      await api.updateMatch(match.id, { scenes_gaps: next });
                      onChanged();
                    } catch {
                      setGapsError(true);
                    } finally {
                      setSavingGaps(false);
                    }
                  }}
                />{" "}
                Incluir ratos entre puntos en el 3D
              </label>
              {gapsError && <p className="error">No se pudo guardar. Prueba otra vez.</p>}
              <p className="muted small">Si lo desactivas, solo se preparan las jugadas y el 3D tarda casi la mitad.</p>
            </details>
            <details><summary>Anotar puntos y postura a mano</summary>
              <Tactics key={match.id} id={match.id} pause={() => {
                const video = videoRef.current!;
                video.pause();
                return Math.min(video.currentTime, Math.max(0, match.duration_sec - 0.04));
              }} replay={at => {
                seek(Math.max(0, at - 4));
                videoRef.current?.parentElement?.scrollIntoView({ block: "center" });
                void videoRef.current?.play();
              }} />
            </details>
            {match.calibration && <details><summary>Herramientas de prueba</summary>
              {match.calibration.scoreboard_corners?.length === 4 &&
                <Scoreboard key={match.id + JSON.stringify(match.calibration.scoreboard_corners)} id={match.id} seek={seek} />}
              <BounceMap key={match.id + JSON.stringify(match.calibration.table_corners)} id={match.id} time={t}
                seek={at => { videoRef.current?.pause(); seek(at); }} />
            </details>}
            <div className="row">
              {hasSource && <button onClick={() => onOpenSource(match.source_id)}>Ver el vídeo original</button>}
              <button className="danger" onClick={remove}>Borrar partido</button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
