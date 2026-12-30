import { useEffect, useMemo, useState } from "react";
import { api, type BallTrends } from "../api/client";
import { analyzeBallTypes } from "../util/ballTypes";
import { splitTitle } from "../util/title";

function TrendRow({ name, part, all }: { name: string; part: number; all: number }) {
  const pct = all ? Math.round((100 * part) / all) : 0;
  return <div className="missbar static">
    <span>{name}</span>
    <i aria-hidden="true"><b style={{ width: `${pct}%` }}/></i>
    <span className="n">{part} de {all}</span>
  </div>;
}

/** Cross-match beta breakdown of which opponent ball types (spin + speed + zone) you miss most. */
export function BallTrendsCard({ matchCount }: { matchCount: number }) {
  const [data, setData] = useState<BallTrends>();
  const [excluded, setExcluded] = useState<Set<string>>(() => new Set());

  useEffect(() => {
    if (matchCount < 2) return;
    let current = true;
    api.ballTrends().then(res => {
      if (!current) return;
      setData(res);
      setExcluded(new Set(res.matches.filter(m => /^pro\b/i.test(m.name)).map(m => m.id)));
    }, () => undefined);
    return () => { current = false; };
  }, [matchCount]);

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

  if (matches.length < 2) return null;

  const toggle = (id: string) => setExcluded(old => {
    const next = new Set(old);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    return next;
  });

  const withSpin = balls.filter(b => b.spin).length;

  return <details className="trends">
    <summary>
      Qué bolas fallas más entre partidos <span className="badge">beta</span>
    </summary>
    <div className="trends-body">
      <div className="chips" role="group" aria-label="Partidos incluidos">
        {matches.map(m => {
          const on = !excluded.has(m.id);
          return <button key={m.id} type="button" aria-pressed={on} onClick={() => toggle(m.id)}>
            {splitTitle(m.name).name}
          </button>;
        })}
      </div>
      {!selected.length ? (
        <p className="muted small">Elige al menos un partido para ver tus tendencias.</p>
      ) : (
        <>
          <p className="muted small">
            {`${balls.length} bolas recibidas en ${selected.length} ${selected.length === 1 ? "partido" : "partidos"} (${withSpin} con efecto estimado).`}
          </p>
          {summary.bySpin.length > 0 && <>
            <h4>Por efecto del rival</h4>
            {summary.bySpin.map(b => <TrendRow key={b.key} name={b.label} part={b.missed.length} all={b.all.length}/>)}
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
            Beta: efecto estimado por la curva de vuelo (sin saques ni efecto lateral).
          </p>
        </>
      )}
    </div>
  </details>;
}
