import { useEffect, useMemo, useRef, useState } from "react";
import { api, type BallTrends, type MatchEvolutionStats } from "../api/client";
import { analyzeBallTypes } from "../util/ballTypes";
import { splitTitle, titleDateKey } from "../util/title";

type TrendsMatch = BallTrends["matches"][number];
type SparkPoint = { id: string; label: string; part: number; all: number; pct: number };

function TrendRow({ name, part, all }: { name: string; part: number; all: number }) {
  const pct = all ? Math.round((100 * part) / all) : 0;
  return <div className="missbar static">
    <span>{name}</span>
    <i aria-hidden="true"><b style={{ width: `${pct}%` }}/></i>
    <span className="n">{part} de {all}</span>
  </div>;
}

function pctOf(part: number, all: number): number | null {
  return all > 0 ? Math.round((100 * part) / all) : null;
}

function fmtPct(part: number, all: number): string {
  const p = pctOf(part, all);
  return p === null ? "—" : `${p} %`;
}

function EvoCard({ title, series, tone }: {
  title: string;
  series: SparkPoint[];
  tone: "good" | "warn";
}) {
  const totalPart = series.reduce((a, p) => a + p.part, 0);
  const totalAll = series.reduce((a, p) => a + p.all, 0);
  const mean = pctOf(totalPart, totalAll);
  const latest = series.length >= 2 ? series[series.length - 1].pct : null;
  const W = 120, H = 32, padX = 6, padY = 5;
  const coords = series.map((p, i) => ({
    ...p,
    x: series.length > 1 ? padX + (i / (series.length - 1)) * (W - 2 * padX) : W / 2,
    y: H - padY - (p.pct / 100) * (H - 2 * padY),
  }));
  const points = coords.map(c => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");

  return <div className="evo-card">
    <div className="evo-head">
      <span>{title}</span>
      {mean !== null && <span>Media</span>}
    </div>
    <div className="evo-val">
      <strong>{mean === null ? "—" : `${mean} %`}</strong>
      {latest !== null && <span className="muted small">{`Último ${latest} %`}</span>}
    </div>
    {coords.length >= 2 && (
      <svg className={`evo-spark ${tone}`} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Evolución de ${title}`}>
        <line className="mid" x1={padX} y1={H / 2} x2={W - padX} y2={H / 2}/>
        <polyline points={points}/>
        {coords.map(c => (
          <circle key={c.id} cx={c.x} cy={c.y} r="3">
            <title>{`${c.label}: ${c.pct} % (${c.part} de ${c.all})`}</title>
          </circle>
        ))}
      </svg>
    )}
  </div>;
}

function sortChronological(list: TrendsMatch[]): TrendsMatch[] {
  return [...list]
    .map((m, idx) => ({ m, idx, key: titleDateKey(m.name) }))
    .sort((a, b) => {
      if (a.key && b.key) return a.key !== b.key ? a.key.localeCompare(b.key) : a.m.name.localeCompare(b.m.name);
      if (a.key) return -1;
      if (b.key) return 1;
      return a.idx - b.idx;
    })
    .map(item => item.m);
}

function EvolutionView({ matches, onOpenMatch }: {
  matches: TrendsMatch[];
  onOpenMatch?: (id: string) => void;
}) {
  const ordered = useMemo(() => sortChronological(matches), [matches]);
  const withStats = useMemo(
    () => ordered.filter((m): m is TrendsMatch & { stats: MatchEvolutionStats } => Boolean(m.stats)),
    [ordered],
  );

  const seriesOf = (pick: (s: MatchEvolutionStats) => [number, number]): SparkPoint[] =>
    withStats.flatMap(m => {
      const [part, all] = pick(m.stats);
      const pct = pctOf(part, all);
      return pct === null ? [] : [{ id: m.id, label: splitTitle(m.name).name, part, all, pct }];
    });

  const hasAny = withStats.some(m =>
    m.stats.points_total > 0 || m.stats.fh_total > 0 || m.stats.bh_total > 0 || m.stats.avg_hits !== null,
  );
  if (!hasAny) {
    return <p className="muted small">No hay suficientes datos de evolución en los partidos elegidos.</p>;
  }

  const backLiftSeries = seriesOf(s => [s.back_lift_n ?? 0, s.back_classified_n ?? 0]);
  const backMissSeries = seriesOf(s => [s.back_miss_n ?? 0, s.back_faced_n ?? 0]);
  const hasSpinEvo = backLiftSeries.length > 0 || backMissSeries.length > 0;

  return <>
    <div className="evo-grid">
      <EvoCard title="Saque ganado" tone="good" series={seriesOf(s => [s.serve_won, s.serve_total])}/>
      <EvoCard title="Resto ganado" tone="good" series={seriesOf(s => [s.return_won, s.return_total])}/>
      <EvoCard title="Fallos de derecha" tone="warn" series={seriesOf(s => [s.fh_miss, s.fh_total])}/>
      <EvoCard title="Fallos de revés" tone="warn" series={seriesOf(s => [s.bh_miss, s.bh_total])}/>
      {backLiftSeries.length > 0 && (
        <EvoCard title="Apertura ante cortada" tone="good" series={backLiftSeries}/>
      )}
      {backMissSeries.length > 0 && (
        <EvoCard title="Fallos ante cortada" tone="warn" series={backMissSeries}/>
      )}
    </div>
    <div className="evo-table-wrap">
      <table className="evo-table">
        <thead>
          <tr>
            <th>Partido</th>
            <th>Sets</th>
            <th>Puntos</th>
            <th>Saque</th>
            <th>Resto</th>
            <th>Fallos D / R</th>
            {hasSpinEvo && <th>Apert. cort.</th>}
            <th>Golpes/pto</th>
          </tr>
        </thead>
        <tbody>
          {withStats.map(m => {
            const s = m.stats;
            const { name, date } = splitTitle(m.name);
            const setsText = s.games.length
              ? `${s.games.filter(([a, b]) => a > b).length}–${s.games.filter(([a, b]) => b > a).length}`
              : "—";
            const setsTitle = s.games.length ? s.games.map(([a, b]) => `${a}–${b}`).join(" · ") : undefined;
            const ptsPct = pctOf(s.points_won, s.points_total);
            const fh = fmtPct(s.fh_miss, s.fh_total);
            const bh = fmtPct(s.bh_miss, s.bh_total);
            const missText = s.fh_total || s.bh_total ? `${fh} / ${bh}` : "—";
            return <tr key={m.id}>
              <td>
                {onOpenMatch ? (
                  <button type="button" className="evo-match-btn" aria-label={`Abrir ${name}`}
                    onClick={() => onOpenMatch(m.id)}>{name}</button>
                ) : <span>{name}</span>}
                {date && <div className="muted small">{date}</div>}
              </td>
              <td title={setsTitle}>{setsText}</td>
              <td>{ptsPct !== null ? `${s.points_won}/${s.points_total} (${ptsPct} %)` : "—"}</td>
              <td title={s.serve_total ? `${s.serve_won} de ${s.serve_total}` : undefined}>
                {fmtPct(s.serve_won, s.serve_total)}
              </td>
              <td title={s.return_total ? `${s.return_won} de ${s.return_total}` : undefined}>
                {fmtPct(s.return_won, s.return_total)}
              </td>
              <td title={s.fh_total || s.bh_total
                ? `${s.fh_miss} de ${s.fh_total} · ${s.bh_miss} de ${s.bh_total}` : undefined}>
                {missText}
              </td>
              {hasSpinEvo && (
                <td title={s.back_classified_n
                  ? `${s.back_lift_n ?? 0} de ${s.back_classified_n}` : undefined}>
                  {fmtPct(s.back_lift_n ?? 0, s.back_classified_n ?? 0)}
                </td>
              )}
              <td>{s.avg_hits !== null ? s.avg_hits.toFixed(1) : "—"}</td>
            </tr>;
          })}
        </tbody>
      </table>
    </div>
    <p className="muted small">
      Ordenado por fecha del título cuando la incluye. Los porcentajes de saque, resto y puntos salen de las jugadas con ganador conocido.
    </p>
  </>;
}

/** Cross-match beta breakdown: toughest opponent balls and match-to-match evolution. */
export function BallTrendsCard({ matchCount, onOpenMatch }: {
  matchCount: number;
  onOpenMatch?: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<"balls" | "evolution">("balls");
  const [data, setData] = useState<BallTrends>();
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const [excluded, setExcluded] = useState<Set<string>>(() => new Set());
  const loadedCount = useRef<number | null>(null);
  const initialized = useRef(false);

  useEffect(() => {
    if (!open || matchCount < 2 || loadedCount.current === matchCount) return;
    let current = true;
    setLoading(true);
    setFailed(false);
    api.ballTrends().then(res => {
      if (!current) return;
      loadedCount.current = matchCount;
      setData(res);
      if (!initialized.current) {
        initialized.current = true;
        setExcluded(new Set(res.matches.filter(m => /^pro\b/i.test(m.name)).map(m => m.id)));
      }
      setLoading(false);
    }, () => {
      if (!current) return;
      setFailed(true);
      setLoading(false);
    });
    return () => { current = false; };
  }, [open, matchCount]);

  const matches = data?.matches ?? [];
  const selected = useMemo(
    () => matches.filter(m => !excluded.has(m.id)),
    [matches, excluded],
  );
  const balls = useMemo(
    () => selected.flatMap(m => m.balls),
    [selected],
  );
  const summary = useMemo(() => analyzeBallTypes(balls, 4), [balls]);

  if (matchCount < 2) return null;

  const toggle = (id: string) => setExcluded(old => {
    const next = new Set(old);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return next;
  });

  const withSpin = balls.filter(b => b.spin).length;

  return <details className="trends" onToggle={e => setOpen(e.currentTarget.open)}>
    <summary>
      Tendencias entre partidos <span className="badge">beta</span>
    </summary>
    <div className="trends-body">
      {loading && !data ? (
        <p className="muted small">Cargando tendencias…</p>
      ) : failed ? (
        <p className="muted small">No se pudieron cargar las tendencias.</p>
      ) : matches.length < 2 ? (
        <p className="muted small">Necesitas al menos 2 partidos analizados con mesa marcada.</p>
      ) : <>
        <div className="chips" role="group" aria-label="Partidos incluidos">
          {matches.map(m => {
            const on = !excluded.has(m.id);
            return <button key={m.id} type="button" aria-pressed={on} onClick={() => toggle(m.id)}>
              {splitTitle(m.name).name}
            </button>;
          })}
        </div>
        <div className="choices two" role="group" aria-label="Vista de tendencias">
          <button type="button" aria-pressed={tab === "balls"} onClick={() => setTab("balls")}>
            Bolas que fallas
          </button>
          <button type="button" aria-pressed={tab === "evolution"} onClick={() => setTab("evolution")}>
            Tu evolución
          </button>
        </div>
        {!selected.length ? (
          <p className="muted small">Elige al menos un partido para ver tus tendencias.</p>
        ) : tab === "evolution" ? (
          <EvolutionView matches={selected} onOpenMatch={onOpenMatch}/>
        ) : !balls.length ? (
          <p className="muted small">Todavía no hay suficientes trayectorias de bola en los partidos elegidos.</p>
        ) : (
          <>
            <p className="muted small">
              {`${balls.length} bolas recibidas en ${selected.length} ${selected.length === 1 ? "partido" : "partidos"} (${withSpin} con efecto estimado).`}
            </p>
            {summary.bySpin.length > 0 && <>
              <h4>Por efecto del rival</h4>
              {summary.bySpin.map(b => <TrendRow key={b.key} name={b.label} part={b.missed.length} all={b.all.length}/>)}
              {summary.byServeSpin.map(b => <TrendRow key={b.key} name={b.label} part={b.missed.length} all={b.all.length}/>)}
            </>}
            {summary.byPace.length > 0 && <>
              <h4>Por velocidad del rival</h4>
              {summary.byPace.map(b => <TrendRow key={b.key} name={b.label} part={b.missed.length} all={b.all.length}/>)}
            </>}
            {summary.combos.length > 0 && <>
              <h4>Tipos de bola que más te cuestan</h4>
              {summary.combos.map(b => <TrendRow key={b.key} name={b.label} part={b.missed.length} all={b.all.length}/>)}
            </>}
            <p className="muted small">
              Beta: efecto estimado por física 3D de vuelo, rebote y gesto del jugador (incluye saques).
            </p>
          </>
        )}
      </>}
    </div>
  </details>;
}
