import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  ApiError,
  api,
  type CoachDiagram,
  type CoachDrill,
  type CoachExample,
  type CoachPlan,
} from "../api/client";
import { language } from "../i18n";
import { fmtTime } from "../util/time";
import { splitTitle } from "../util/title";

function pct(rate: number | null): string {
  return rate === null ? "—" : `${Math.round(rate * 100)} %`;
}

/** Animated ITTF table diagram matching TT-data's quiet light aesthetic. */
function DrillCourtSvg({ diagram }: { diagram: CoachDiagram }) {
  const uid = useId().replace(/:/g, "");
  const feedId = `arr-feed-${uid}`;
  const goalId = `arr-goal-${uid}`;
  const W = 220;
  const H = 290;
  const padX = 28;
  const padY = 26;
  const tw = W - 2 * padX;
  const th = H - 2 * padY;
  const px = (x: number) => padX + x * tw;
  const py = (y: number) => padY + y * th;

  const [fx, fy] = [px(diagram.from_pt[0]), py(diagram.from_pt[1])];
  const [b1x, b1y] = [px(diagram.bounce_1[0]), py(diagram.bounce_1[1])];
  const [b2x, b2y] = [px(diagram.bounce_2[0]), py(diagram.bounce_2[1])];
  const [zx0, zy0, zx1, zy1] = diagram.target_zone;
  const netY = padY + th / 2;

  // Curved quadratic paths so trajectories feel alive and readable
  const m1x = (fx + b1x) / 2 + (b1x >= fx ? 8 : -8);
  const m1y = (fy + b1y) / 2;
  const m2x = (b1x + b2x) / 2 + (b2x >= b1x ? -10 : 10);
  const m2y = (b1y + b2y) / 2;
  const feedCol = diagram.spin === "back" ? "#475569" : "#d9702b";

  return (
    <figure className="drill-court">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={diagram.note}
        className="drill-svg"
      >
        <defs>
          <marker id={feedId} markerWidth="7" markerHeight="7" refX="5" refY="3.5" orient="auto">
            <path d="M0,0 L7,3.5 L0,7 Z" fill={feedCol} />
          </marker>
          <marker id={goalId} markerWidth="8" markerHeight="8" refX="5.5" refY="4" orient="auto">
            <path d="M0,0 L8,4 L0,8 Z" fill="#0f8a72" />
          </marker>
        </defs>

        {/* Quiet light table surface (matches Court.tsx & PDF) */}
        <rect x={padX} y={padY} width={tw} height={th} rx="6" fill="#dcebe7" stroke="#fff" strokeWidth="2.5" />
        <line x1={padX + tw / 2} y1={padY} x2={padX + tw / 2} y2={padY + th} stroke="#fff" strokeWidth="1.5" />
        {/* Net */}
        <line x1={padX - 10} y1={netY} x2={padX + tw + 10} y2={netY} stroke="#8f9aa3" strokeWidth="3.5" />
        <line x1={padX - 10} y1={netY - 1} x2={padX + tw + 10} y2={netY - 1} stroke="#14181c" strokeWidth="1.8" />

        {/* Pulsing emerald target zone */}
        <rect
          className="drill-target-zone"
          x={px(zx0)}
          y={py(zy0)}
          width={Math.max(12, px(zx1) - px(zx0))}
          height={Math.max(12, py(zy1) - py(zy0))}
          rx="6"
          fill="rgba(15,138,114,.20)"
          stroke="#0f8a72"
          strokeWidth="2"
        />

        {/* Animated trajectory 1: feed/serve */}
        <path
          className="drill-path-feed"
          d={`M ${fx} ${fy} Q ${m1x} ${m1y} ${b1x} ${b1y}`}
          fill="none"
          stroke={feedCol}
          strokeWidth="2.5"
          strokeDasharray="6 5"
          markerEnd={`url(#${feedId})`}
        />
        {/* Animated trajectory 2: target return/attack */}
        <path
          className="drill-path-goal"
          d={`M ${b1x} ${b1y} Q ${m2x} ${m2y} ${b2x} ${b2y}`}
          fill="none"
          stroke="#0f8a72"
          strokeWidth="3"
          strokeDasharray="7 5"
          markerEnd={`url(#${goalId})`}
        />

        {/* Step markers 1 & 2 */}
        <circle cx={b1x} cy={b1y} r="8.5" fill="#fff" stroke={feedCol} strokeWidth="2.2" />
        <text x={b1x} y={b1y + 3.5} textAnchor="middle" fill={feedCol} fontSize="10" fontWeight="700">1</text>
        <circle cx={b2x} cy={b2y} r="8.5" fill="#0f8a72" stroke="#fff" strokeWidth="2" />
        <text x={b2x} y={b2y + 3.5} textAnchor="middle" fill="#fff" fontSize="10" fontWeight="700">2</text>

        {/* End labels */}
        <text x={W / 2} y={16} textAnchor="middle" className="drill-svg-lbl">Rival</text>
        <text x={W / 2} y={H - 8} textAnchor="middle" className="drill-svg-lbl drill-svg-lbl-me">Tú</text>
      </svg>
      <figcaption className="muted small">{diagram.note}</figcaption>
    </figure>
  );
}

/** Inline clipped rally preview player so mistakes can be reviewed without leaving the Coach view. */
function ExampleClipPlayer({
  clip,
  onClose,
  onOpenMatch,
}: {
  clip: CoachExample;
  onClose: () => void;
  onOpenMatch: (id: string) => void;
}) {
  const ref = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    const startAt = Math.max(0, clip.start - 0.3);
    const endAt = clip.end + 0.6;
    const seek = () => {
      v.currentTime = startAt;
      void v.play().catch(() => {});
    };
    const onTime = () => {
      if (v.currentTime >= endAt) v.currentTime = startAt;
    };
    v.addEventListener("loadedmetadata", seek);
    v.addEventListener("timeupdate", onTime);
    if (v.readyState >= 1) seek();
    return () => {
      v.removeEventListener("loadedmetadata", seek);
      v.removeEventListener("timeupdate", onTime);
    };
  }, [clip]);

  return (
    <div className="coach-clip-box">
      <div className="coach-clip-head">
        <span className="small">
          <strong>{splitTitle(clip.match_name).name}</strong> · {fmtTime(clip.serve)}
        </span>
        <div className="coach-clip-actions">
          <button type="button" className="link small" onClick={() => onOpenMatch(clip.match_id)}>
            Abrir partido
          </button>
          <button type="button" className="link small" onClick={onClose}>
            Cerrar
          </button>
        </div>
      </div>
      <video
        ref={ref}
        src={api.matchVideoUrl(clip.match_id)}
        controls
        playsInline
        muted
        className="coach-clip-video"
      />
    </div>
  );
}

function ProgressMeter({ drill }: { drill: CoachDrill }) {
  const p = drill.progress;
  const beforePct = p.before_rate !== null ? Math.round(p.before_rate * 100) : null;
  const afterPct = p.after_rate !== null ? Math.round(p.after_rate * 100) : null;

  return (
    <div className="coach-progress">
      <div className="coach-progress-head">
        <span className="small muted">Progreso en partidos (Antes → Ahora)</span>
        {p.status === "collecting" ? (
          <span className="coach-pill collecting">
            {`Recogiendo datos (${p.after_n}/${p.min_opps})`}
          </span>
        ) : p.status === "improved" ? (
          <span className="coach-pill improved">
            {`✓ Superado (${Math.round((p.prob_improved ?? 0) * 100)} %)`}
          </span>
        ) : p.status === "trending" ? (
          <span className="coach-pill trending">↗ Tendencia positiva</span>
        ) : (
          <span className="coach-pill steady">En progreso</span>
        )}
      </div>

      <div className="coach-bars">
        <div className="coach-bar-row">
          <span className="small muted">Antes</span>
          <div className="coach-track">
            {p.before_ci && (
              <span
                className="coach-ci"
                style={{
                  left: `${p.before_ci[0] * 100}%`,
                  width: `${Math.max(2, (p.before_ci[1] - p.before_ci[0]) * 100)}%`,
                }}
              />
            )}
            {beforePct !== null && (
              <span className="coach-dot before" style={{ left: `${beforePct}%` }} />
            )}
          </div>
          <span className="small num">
            {p.before_n > 0 ? `${pct(p.before_rate)} (${p.before_ok}/${p.before_n})` : "—"}
          </span>
        </div>

        <div className="coach-bar-row">
          <span className="small muted">Ahora</span>
          <div className="coach-track">
            {p.after_ci && p.after_n > 0 && (
              <span
                className="coach-ci after"
                style={{
                  left: `${p.after_ci[0] * 100}%`,
                  width: `${Math.max(2, (p.after_ci[1] - p.after_ci[0]) * 100)}%`,
                }}
              />
            )}
            {afterPct !== null && p.after_n > 0 && (
              <span className="coach-dot after" style={{ left: `${afterPct}%` }} />
            )}
          </div>
          <span className="small num">
            {p.after_n > 0 ? `${pct(p.after_rate)} (${p.after_ok}/${p.after_n})` : "Sin partidos nuevos"}
          </span>
        </div>
      </div>
    </div>
  );
}

function DrillCard({
  drill,
  onLogged,
  onDismiss,
  onOpenMatch,
}: {
  drill: CoachDrill;
  onLogged: (plan: CoachPlan) => void;
  onDismiss: (id: string) => void;
  onOpenMatch: (matchId: string) => void;
}) {
  const [logging, setLogging] = useState(false);
  const [hits, setHits] = useState(drill.target_hits);
  const [saving, setSaving] = useState(false);
  const [sessionErr, setSessionErr] = useState("");
  const [activeClip, setActiveClip] = useState<CoachExample | null>(null);

  async function submitSession() {
    setSaving(true);
    setSessionErr("");
    try {
      const updated = await api.logCoachSession(drill.id, hits, drill.target_total, language);
      onLogged(updated);
      setLogging(false);
    } catch (e) {
      setSessionErr(e instanceof ApiError ? e.message : "No se pudo guardar la sesión.");
    } finally {
      setSaving(false);
    }
  }

  const improved = drill.progress.status === "improved";

  return (
    <article className={`card drill-card${improved ? " is-improved" : ""}`}>
      <div className="drill-layout">
        <DrillCourtSvg diagram={drill.diagram} />

        <div className="drill-main">
          <div className="drill-top">
            <div>
              <h3>{drill.title}</h3>
              <p className="drill-prescription">
                <strong>{drill.prescription}</strong> · <span>{drill.target_label}</span>
              </p>
            </div>
            <button
              type="button"
              className="link small"
              aria-label="Quitar ejercicio del plan"
              onClick={() => onDismiss(drill.id)}
            >
              Quitar
            </button>
          </div>

          <ul className="drill-steps">
            {drill.how_to.map((step, i) => (
              <li key={i}>{step}</li>
            ))}
          </ul>

          <ProgressMeter drill={drill} />

          <div className="drill-actions">
            {!logging ? (
              <button type="button" className="primary" onClick={() => setLogging(true)}>
                + Registrar práctica
              </button>
            ) : (
              <div className="drill-logger">
                <label className="small">
                  Aciertos
                  <input
                    type="number"
                    min={0}
                    max={drill.target_total}
                    value={hits}
                    onChange={e => setHits(Math.max(0, Math.min(drill.target_total, Number(e.target.value) || 0)))}
                  />
                  <span>{`/ ${drill.target_total}`}</span>
                </label>
                <button type="button" className="primary" disabled={saving} onClick={submitSession}>
                  Guardar
                </button>
                <button type="button" className="link small" onClick={() => setLogging(false)}>
                  Cancelar
                </button>
              </div>
            )}

            {drill.examples.length > 0 && (
              <div className="opening-chips">
                {drill.examples.map((ex, i) => (
                  <button
                    key={`${ex.match_id}-${ex.rally}`}
                    type="button"
                    aria-pressed={activeClip?.match_id === ex.match_id && activeClip?.rally === ex.rally}
                    onClick={() => setActiveClip(ex)}
                  >
                    {`▶ Fallo #${i + 1}`}
                  </button>
                ))}
              </div>
            )}
          </div>

          {sessionErr && <p className="error small">{sessionErr}</p>}

          {drill.sessions.length > 0 && (
            <div className="drill-sessions">
              <span className="muted small">Sesiones registradas:</span>
              {drill.sessions.slice(-5).map(s => {
                const ok = s.hits >= drill.target_hits;
                return (
                  <span key={s.id} className={`session-chip${ok ? " hit" : ""}`}>
                    {`${s.date.slice(5)} · ${s.hits}/${s.total}`}
                  </span>
                );
              })}
            </div>
          )}

          {activeClip && (
            <ExampleClipPlayer
              clip={activeClip}
              onClose={() => setActiveClip(null)}
              onOpenMatch={onOpenMatch}
            />
          )}
        </div>
      </div>
    </article>
  );
}

/** Dedicated weekly Coach view (#/plan): 2-3 visual drills, practice logger, and Bayesian progress. */
export function CoachView({ onOpenMatch }: { onOpenMatch: (id: string) => void }) {
  const [plan, setPlan] = useState<CoachPlan | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      setPlan(await api.coachPlan(language));
    } catch {
      setError("No se pudo cargar tu plan de entrenamiento.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  async function refresh() {
    setRefreshing(true);
    setError("");
    try {
      setPlan(await api.refreshCoachPlan(language));
    } catch {
      setError("No se pudieron actualizar las sugerencias.");
    } finally {
      setRefreshing(false);
    }
  }

  async function dismiss(id: string) {
    try {
      setPlan(await api.dismissCoachDrill(id, language));
    } catch {
      setError("No se pudo quitar el ejercicio.");
    }
  }

  if (loading) {
    return (
      <section className="coach-view">
        <p className="muted">Cargando tu plan de entrenamiento…</p>
      </section>
    );
  }

  return (
    <section className="coach-view">
      <header className="coach-hero card">
        <div className="coach-hero-top">
          <div>
            <span className="coach-kicker">{`Entrenador · ${plan?.week ?? ""}`}</span>
            <h1>Tu plan semanal</h1>
          </div>
          <button type="button" disabled={refreshing} onClick={refresh}>
            {refreshing ? "Actualizando…" : "↻ Actualizar sugerencias"}
          </button>
        </div>
        <p className="coach-headline">{plan?.headline}</p>
        {plan && plan.drills.length > 0 && (
          <p className="muted small">
            {`${plan.drills.length} ejercicios activos · ${plan.total_sessions} sesiones registradas · basado en ${plan.match_count} partidos (sin partidos Pro)`}
          </p>
        )}
      </header>

      {error && <p className="error">{error}</p>}

      {plan && plan.drills.length === 0 ? (
        <div className="card">
          <p className="muted">
            Todavía no hay ejercicios activos. Analiza tus partidos con marcador o pulsa «+ Entrenar esto» en cualquier prioridad de un partido.
          </p>
        </div>
      ) : (
        <div className="coach-grid">
          {plan?.drills.map(drill => (
            <DrillCard
              key={drill.id}
              drill={drill}
              onLogged={setPlan}
              onDismiss={dismiss}
              onOpenMatch={onOpenMatch}
            />
          ))}
        </div>
      )}
    </section>
  );
}
