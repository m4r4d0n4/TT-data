import { useEffect, useState } from "react";
import { ApiError, api, type ExportMatchStatus, type MatchReport } from "../api/client";
import type { JobStatus } from "../api/types";
import { t as translate } from "../i18n";
import { JobBar } from "./JobBar";

/** Condensed broadcast-style MP4 match exporter with live TV scorebug & serve indicator. */
export function ExportMatch({ id, report }: { id: string; report: MatchReport }) {
  const played = report.rallies.filter(r => r.winner !== "none");
  const hasWinners = played.some(r => r.winner === "me" || r.winner === "rival");

  const [open, setOpen] = useState(false);
  const [playerName, setPlayerName] = useState(() => translate("Tú"));
  const [rivalName, setRivalName] = useState(() => translate("Rival"));
  const [showScore, setShowScore] = useState(hasWinners);
  const [status, setStatus] = useState<ExportMatchStatus | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setShowScore(hasWinners);
  }, [hasWinners, id]);

  useEffect(() => {
    if (!open) return;
    let current = true;
    api.exportMatchStatus(id).then(
      s => {
        if (!current) return;
        setStatus(s);
        setJob(s.job);
      },
      () => {},
    );
    return () => {
      current = false;
    };
  }, [id, open]);

  const active = job && (job.status === "queued" || job.status === "running");

  useEffect(() => {
    if (!active || !job) return;
    let current = true;
    const timer = window.setInterval(async () => {
      try {
        const next = await api.job(job.job_id);
        if (!current) return;
        setJob(next);
        if (next.status === "completed" || next.status === "failed") {
          const fresh = await api.exportMatchStatus(id);
          if (current) setStatus(fresh);
        }
      } catch {
        // transient poll error
      }
    }, 1000);
    return () => {
      current = false;
      window.clearInterval(timer);
    };
  }, [active, job, id]);

  if (!played.length) return null;

  const estMin = Math.max(
    1,
    Math.round(played.reduce((acc, r) => acc + Math.max(0.5, r.end - r.start + 1.3), 0) / 60),
  );

  async function start() {
    setBusy(true);
    setError("");
    try {
      const created = await api.startExportMatch(id, {
        player_name: playerName.trim() || "Tú",
        rival_name: rivalName.trim() || "Rival",
        show_score: hasWinners && showScore,
      });
      setJob(created);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "No se pudo iniciar la exportación.");
    } finally {
      setBusy(false);
    }
  }

  const sizeMb = status?.size_bytes ? Math.max(1, Math.round(status.size_bytes / (1024 * 1024))) : null;

  return (
    <details
      className="export-box"
      open={open}
      onToggle={e => setOpen((e.currentTarget as HTMLDetailsElement).open)}
    >
      <summary>
        <span>Exportar partido editado (MP4)</span>
        <span className="muted small">
          {`${played.length} jugadas · ~${estMin} min`}
        </span>
      </summary>
      <div className="export-body">
        <p className="muted small">
          Recorta todos los tiempos muertos y monta un MP4 continuo con el marcador TV y la bolita de saque abajo a la izquierda.
        </p>
        <div className="export-names">
          <label>
            <span>Tu nombre</span>
            <input
              type="text"
              maxLength={32}
              value={playerName}
              onChange={e => setPlayerName(e.target.value)}
              disabled={!!active || busy}
            />
          </label>
          <label>
            <span>Rival</span>
            <input
              type="text"
              maxLength={32}
              value={rivalName}
              onChange={e => setRivalName(e.target.value)}
              disabled={!!active || busy}
            />
          </label>
        </div>
        <label className="export-check">
          <input
            type="checkbox"
            checked={hasWinners && showScore}
            disabled={!hasWinners || !!active || busy}
            onChange={e => setShowScore(e.target.checked)}
          />{" "}
          Incluir marcador TV y saque
        </label>
        {!hasWinners && (
          <p className="muted small">
            Marca quién gana los puntos para incluir el marcador.
          </p>
        )}
        <div className="export-actions">
          <button
            type="button"
            className="primary"
            disabled={!!active || busy}
            onClick={start}
          >
            {active
              ? "Generando vídeo…"
              : status?.ready
                ? "Volver a generar vídeo"
                : `Generar vídeo (${played.length} jugadas)`}
          </button>
          {status?.ready && !active && (
            <a
              className="button-link"
              href={api.exportMatchUrl(id)}
              download={status.filename ?? "partido.mp4"}
            >
              {sizeMb ? `⬇ Descargar MP4 (${sizeMb} MB)` : "⬇ Descargar MP4"}
            </a>
          )}
        </div>
        <JobBar job={job} />
        {error && <p className="error">{error}</p>}
      </div>
    </details>
  );
}
