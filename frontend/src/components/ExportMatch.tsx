import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  type ExportMatchStatus,
  type HighlightsPreview,
  type MatchReport,
  type ReportRally,
} from "../api/client";
import type { JobStatus } from "../api/types";
import { language, t as translate } from "../i18n";
import { fmtTime } from "../util/time";
import { JobBar } from "./JobBar";

type Mode = "highlights" | "full" | "pdf";
type Play = (title: string, rallies: ReportRally[]) => void;

/** Condensed match, best-rallies Reel & shareable PDF report exporter. */
export function ExportMatch({ id, report, play }: { id: string; report: MatchReport; play: Play }) {
  const played = report.rallies.filter(r => r.winner !== "none");
  const hasWinners = played.some(r => r.winner === "me" || r.winner === "rival");
  const hasMyWins = played.some(r => r.winner === "me");

  const [open, setOpen] = useState(false);
  const [mode, setMode] = useState<Mode>("highlights");
  const [playerName, setPlayerName] = useState(() => translate("Tú"));
  const [rivalName, setRivalName] = useState(() => translate("Rival"));
  const [showScore, setShowScore] = useState(hasWinners);
  const [showTrailReel, setShowTrailReel] = useState(true);
  const [showTrailFull, setShowTrailFull] = useState(false);
  const [show3DReel, setShow3DReel] = useState(true);
  const [show3DFull, setShow3DFull] = useState(false);
  const [style, setStyle] = useState<"ball" | "players">("players");
  const [camera, setCamera] = useState<"orbit" | "follow">("orbit");
  const [anonymizePdf, setAnonymizePdf] = useState(false);

  // Best-rallies reel options
  const [topN, setTopN] = useState<5 | 8 | 12>(8);
  const [onlyWon, setOnlyWon] = useState(true);
  const [vertical, setVertical] = useState(false);
  const [preview, setPreview] = useState<HighlightsPreview | null>(null);

  const [fullStatus, setFullStatus] = useState<ExportMatchStatus | null>(null);
  const [fullJob, setFullJob] = useState<JobStatus | null>(null);
  const [reelStatus, setReelStatus] = useState<ExportMatchStatus | null>(null);
  const [reelJob, setReelJob] = useState<JobStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  // Track jobs started by the user in this session so we auto-download once when finished.
  const autoDownloadIds = useRef<Set<string>>(new Set());

  function triggerDownload(href: string, filename: string) {
    const sep = href.includes("?") ? "&" : "?";
    const a = document.createElement("a");
    a.href = `${href}${sep}v=${Date.now()}`;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  useEffect(() => {
    setShowScore(hasWinners);
  }, [hasWinners, id]);

  useEffect(() => {
    if (!open) return;
    let current = true;
    api.exportMatchStatus(id).then(
      s => {
        if (!current) return;
        setFullStatus(s);
        setFullJob(s.job);
      },
      () => {},
    );
    api.exportHighlightsStatus(id).then(
      s => {
        if (!current) return;
        setReelStatus(s);
        setReelJob(s.job);
      },
      () => {},
    );
    return () => {
      current = false;
    };
  }, [id, open]);

  useEffect(() => {
    if (!open || mode !== "highlights") return;
    let current = true;
    api.highlightsPreview(id, topN, hasMyWins && onlyWon).then(
      data => {
        if (current) setPreview(data);
      },
      () => {
        if (current) setPreview(null);
      },
    );
    return () => {
      current = false;
    };
  }, [id, open, mode, topN, onlyWon, hasMyWins]);

  const status = mode === "highlights" ? reelStatus : mode === "full" ? fullStatus : null;
  const job = mode === "highlights" ? reelJob : mode === "full" ? fullJob : null;
  const active = job && (job.status === "queued" || job.status === "running");

  const activeReelJobId =
    reelJob && (reelJob.status === "queued" || reelJob.status === "running")
      ? reelJob.job_id
      : null;
  const activeFullJobId =
    fullJob && (fullJob.status === "queued" || fullJob.status === "running")
      ? fullJob.job_id
      : null;

  useEffect(() => {
    if (!activeReelJobId) return;
    let current = true;
    const timer = window.setInterval(async () => {
      try {
        const next = await api.job(activeReelJobId);
        if (!current) return;
        if (next.status === "completed" || next.status === "failed") {
          window.clearInterval(timer);
          const fresh = await api.exportHighlightsStatus(id).catch(() => null);
          if (!current) return;
          if (fresh) setReelStatus(fresh);
          setReelJob(next);
          if (
            next.status === "completed" &&
            fresh?.ready &&
            autoDownloadIds.current.delete(next.job_id)
          ) {
            triggerDownload(api.exportHighlightsUrl(id), fresh.filename ?? "reel.mp4");
          }
          return;
        }
        setReelJob(next);
      } catch {
        // transient poll error
      }
    }, 1000);
    return () => {
      current = false;
      window.clearInterval(timer);
    };
  }, [activeReelJobId, id]);

  useEffect(() => {
    if (!activeFullJobId) return;
    let current = true;
    const timer = window.setInterval(async () => {
      try {
        const next = await api.job(activeFullJobId);
        if (!current) return;
        if (next.status === "completed" || next.status === "failed") {
          window.clearInterval(timer);
          const fresh = await api.exportMatchStatus(id).catch(() => null);
          if (!current) return;
          if (fresh) setFullStatus(fresh);
          setFullJob(next);
          if (
            next.status === "completed" &&
            fresh?.ready &&
            autoDownloadIds.current.delete(next.job_id)
          ) {
            triggerDownload(api.exportMatchUrl(id), fresh.filename ?? "partido.mp4");
          }
          return;
        }
        setFullJob(next);
      } catch {
        // transient poll error
      }
    }, 1000);
    return () => {
      current = false;
      window.clearInterval(timer);
    };
  }, [activeFullJobId, id]);

  if (!played.length) return null;

  const estMin = Math.max(
    1,
    Math.round(played.reduce((acc, r) => acc + Math.max(0.5, r.end - r.start + 1.3), 0) / 60),
  );
  const previewRallies = (preview?.items ?? [])
    .map(it => report.rallies[it.rally])
    .filter(Boolean);

  async function exportPdf(shareIfPossible: boolean) {
    setBusy(true);
    setError("");
    try {
      const { blob, filename } = await api.fetchReportPdf(id, {
        player_name: playerName.trim() || translate("Tú"),
        rival_name: rivalName.trim() || translate("Rival"),
        anonymize: anonymizePdf,
        lang: language,
      });
      if (shareIfPossible && typeof navigator !== "undefined" && navigator.share) {
        const file = new File([blob], filename, { type: "application/pdf" });
        if (!navigator.canShare || navigator.canShare({ files: [file] })) {
          try {
            await navigator.share({ files: [file], title: filename });
            return;
          } catch (e) {
            if (e instanceof DOMException && e.name === "AbortError") return;
          }
        }
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "No se pudo generar el informe PDF.");
    } finally {
      setBusy(false);
    }
  }

  async function start() {
    if (mode === "pdf") {
      await exportPdf(false);
      return;
    }
    setBusy(true);
    setError("");
    try {
      if (mode === "highlights") {
        const created = await api.startExportHighlights(id, {
          player_name: playerName.trim() || translate("Tú"),
          rival_name: rivalName.trim() || translate("Rival"),
          show_score: hasWinners && showScore,
          show_trail: showTrailReel,
          show_3d: show3DReel,
          style_3d: style,
          camera_3d: camera,
          top_n: topN,
          only_won: hasMyWins && onlyWon,
          vertical,
        });
        autoDownloadIds.current.add(created.job_id);
        setReelStatus(prev => (prev ? { ...prev, ready: false } : prev));
        setReelJob(created);
      } else {
        const created = await api.startExportMatch(id, {
          player_name: playerName.trim() || translate("Tú"),
          rival_name: rivalName.trim() || translate("Rival"),
          show_score: hasWinners && showScore,
          show_trail: showTrailFull,
          show_3d: show3DFull,
          style_3d: style,
          camera_3d: camera,
        });
        autoDownloadIds.current.add(created.job_id);
        setFullStatus(prev => (prev ? { ...prev, ready: false } : prev));
        setFullJob(created);
      }
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "No se pudo iniciar la exportación.");
    } finally {
      setBusy(false);
    }
  }

  const sizeMb = status?.size_bytes
    ? Math.max(1, Math.round(status.size_bytes / (1024 * 1024)))
    : null;
  const baseDownloadHref =
    mode === "highlights" ? api.exportHighlightsUrl(id) : api.exportMatchUrl(id);
  const downloadHref = status?.size_bytes
    ? `${baseDownloadHref}?v=${status.size_bytes}`
    : baseDownloadHref;
  const fallbackName = mode === "highlights" ? "reel.mp4" : "partido.mp4";

  return (
    <details
      className="export-box"
      open={open}
      onToggle={e => setOpen((e.currentTarget as HTMLDetailsElement).open)}
    >
      <summary>
        <span>Exportar y compartir</span>
        <span className="muted small">
          {`Reel, partido MP4 (~${estMin} min) o informe PDF`}
        </span>
      </summary>
      <div className="export-body">
        <div className="choices three" role="group" aria-label="Tipo de exportación">
          <button
            type="button"
            aria-pressed={mode === "highlights"}
            onClick={() => {
              setMode("highlights");
              setError("");
            }}
          >
            Mejores jugadas
          </button>
          <button
            type="button"
            aria-pressed={mode === "full"}
            onClick={() => {
              setMode("full");
              setError("");
            }}
          >
            Partido completo
          </button>
          <button
            type="button"
            aria-pressed={mode === "pdf"}
            onClick={() => {
              setMode("pdf");
              setError("");
            }}
          >
            Informe PDF
          </button>
        </div>

        {mode === "highlights" ? (
          <>
            <p className="muted small">
              Elige automáticamente los puntos más largos, rápidos y decisivos del partido, listos para compartir.
            </p>
            <div className="export-options">
              <div className="choices three" role="group" aria-label="Número de jugadas">
                {([5, 8, 12] as const).map(n => (
                  <button
                    key={n}
                    type="button"
                    aria-pressed={topN === n}
                    disabled={!!active || busy}
                    onClick={() => setTopN(n)}
                  >
                    {`Top ${n}`}
                  </button>
                ))}
              </div>
              <div className="choices two" role="group" aria-label="Formato del vídeo">
                <button
                  type="button"
                  aria-pressed={!vertical}
                  disabled={!!active || busy}
                  onClick={() => setVertical(false)}
                >
                  Horizontal 16:9
                </button>
                <button
                  type="button"
                  aria-pressed={vertical}
                  disabled={!!active || busy}
                  onClick={() => setVertical(true)}
                >
                  Vertical 9:16 (Reels)
                </button>
              </div>
            </div>
            {hasMyWins && (
              <label className="export-check">
                <input
                  type="checkbox"
                  checked={onlyWon}
                  disabled={!!active || busy}
                  onChange={e => setOnlyWon(e.target.checked)}
                />{" "}
                Solo puntos ganados por ti
              </label>
            )}
            {preview && preview.items.length > 0 && (
              <div className="reel-preview">
                <div className="reel-preview-head">
                  <span className="muted small">
                    {`Selección actual: ${preview.items.length} jugadas (~${Math.round(preview.duration_sec)} s)`}
                  </span>
                  <button
                    type="button"
                    className="link"
                    onClick={() => play("Mejores jugadas", previewRallies)}
                  >
                    ▶ Ver antes de exportar
                  </button>
                </div>
                <div className="opening-chips">
                  {preview.items.map((it, idx) => {
                    const r = report.rallies[it.rally];
                    return (
                      <button
                        key={it.rally}
                        type="button"
                        disabled={!r}
                        onClick={() => r && play(`Mejor jugada #${idx + 1}`, [r])}
                      >
                        {`#${idx + 1} · ${it.strokes} ${it.strokes === 1 ? "golpe" : "golpes"} · ${fmtTime(it.serve)}`}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </>
        ) : mode === "full" ? (
          <p className="muted small">
            Recorta todos los tiempos muertos y monta un MP4 continuo con el marcador TV y la bolita de saque abajo a la izquierda.
          </p>
        ) : (
          <p className="muted small">
            Genera un PDF de 2 páginas listo para enviar por WhatsApp a tu entrenador o al club: marcador, qué mejorar primero, saque/resto/3.ª bola y mapa de pista.
          </p>
        )}

        {!(mode === "pdf" && anonymizePdf) && (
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
        )}
        {mode === "pdf" ? (
          <>
            <label className="export-check">
              <input
                type="checkbox"
                checked={anonymizePdf}
                disabled={busy}
                onChange={e => setAnonymizePdf(e.target.checked)}
              />{" "}
              Anonimizar (ocultar nombres y título del partido)
            </label>
            <div className="export-actions">
              <button
                type="button"
                className="primary"
                disabled={busy}
                onClick={() => exportPdf(false)}
              >
                {busy ? "Generando PDF…" : "⬇ Descargar informe PDF"}
              </button>
              {typeof navigator !== "undefined" && typeof navigator.share === "function" && (
                <button type="button" disabled={busy} onClick={() => exportPdf(true)}>
                  Compartir PDF
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <label className="export-check">
              <input
                type="checkbox"
                checked={hasWinners && showScore}
                disabled={!hasWinners || !!active || busy}
                onChange={e => setShowScore(e.target.checked)}
              />{" "}
              Incluir marcador TV y saque
            </label>
            <label className="export-check">
              <input
                type="checkbox"
                checked={mode === "highlights" ? showTrailReel : showTrailFull}
                disabled={!!active || busy}
                onChange={e =>
                  mode === "highlights"
                    ? setShowTrailReel(e.target.checked)
                    : setShowTrailFull(e.target.checked)
                }
              />{" "}
              Incluir estela de bola
            </label>
            <label className="export-check">
              <input
                type="checkbox"
                checked={mode === "highlights" ? show3DReel : show3DFull}
                disabled={!!active || busy}
                onChange={e =>
                  mode === "highlights"
                    ? setShow3DReel(e.target.checked)
                    : setShow3DFull(e.target.checked)
                }
              />{" "}
              Incluir transición épica 3D (Bullet Time)
            </label>
            {(mode === "highlights" ? show3DReel : show3DFull) && (
              <div className="export-3d">
                <label>Estilo 3D<select disabled={!!active || busy} value={style}
                  onChange={e => setStyle(e.target.value === "players" ? "players" : "ball")}>
                  <option value="ball">Solo bola (más limpio)</option><option value="players">Con jugadores</option>
                </select></label>
                <label>Cámara 3D<select disabled={!!active || busy} value={camera}
                  onChange={e => setCamera(e.target.value === "follow" ? "follow" : "orbit")}>
                  <option value="orbit">Órbita 3/4</option><option value="follow">Seguir bola</option>
                </select></label>
              </div>
            )}
            {!hasWinners && (
              <p className="muted small">
                Marca quién gana los puntos para incluir el marcador.
              </p>
            )}
            <div className="export-actions">
              <button
                type="button"
                className="primary"
                disabled={!!active || busy || (mode === "highlights" && !preview?.items.length)}
                onClick={start}
              >
                {active
                  ? "Generando vídeo…"
                  : mode === "highlights"
                    ? status?.ready
                      ? "Volver a crear Reel"
                      : `Crear Reel (${preview?.items.length ?? topN} jugadas)`
                    : status?.ready
                      ? "Volver a generar vídeo"
                      : `Generar vídeo (${played.length} jugadas)`}
              </button>
              {status?.ready && !active && (
                <a
                  className="button-link"
                  href={downloadHref}
                  download={status.filename ?? fallbackName}
                >
                  {sizeMb ? `⬇ Descargar MP4 (${sizeMb} MB)` : "⬇ Descargar MP4"}
                </a>
              )}
            </div>
            <JobBar job={job} />
          </>
        )}
        {error && <p className="error">{error}</p>}
      </div>
    </details>
  );
}
