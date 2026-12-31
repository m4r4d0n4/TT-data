import { useState } from "react";
import {
  ApiError,
  api,
  type MatchReport,
  type ReportRally,
  type SpinResponseGroup,
  type SpinResponseNote,
} from "../api/client";
import { language } from "../i18n";

const NOTE_DRILL_PATTERN: Record<string, string> = {
  back_conservative: "spin_back_open",
  back_lift_risky: "spin_back_lift_win",
  back_miss_net: "spin_back_control",
  back_miss_out: "spin_back_control",
  top_miss_high: "spin_top_control",
};

type Play = (title: string, rallies: ReportRally[]) => void;

const pct = (part: number, whole: number) => (whole > 0 ? Math.round((100 * part) / whole) : 0);

function byIndices(report: MatchReport, ids: number[]): ReportRally[] {
  return [...new Set(ids)]
    .sort((a, b) => a - b)
    .map(i => report.rallies[i])
    .filter((r): r is ReportRally => Boolean(r));
}

function noteText(n: SpinResponseNote): string | null {
  switch (n.id) {
    case "back_lift_wins":
      return `Cuando levantas la bola cortada ganas el ${n.lift_pct} % de los puntos (${n.lift_won}/${n.lift_scored}), frente al ${n.push_pct} % cortando de nuevo (${n.push_won}/${n.push_scored}): te compensa abrir antes.`;
    case "back_lift_risky":
      return `Al levantar bola cortada ganas menos puntos (${n.lift_pct} %, ${n.lift_won}/${n.lift_scored}) que manteniéndola cortada (${n.push_pct} %, ${n.push_won}/${n.push_scored}): afina la primera apertura.`;
    case "back_conservative":
      return `Ante bola cortada sueles seguir cortando (${n.push_pct} %, ${n.push_n} veces) y abres solo ${n.lift_n}.`;
    case "back_aggressive":
      return `Buscas abrir a menudo ante bola cortada: la levantas en el ${n.lift_pct} % de tus respuestas (${n.lift_n} veces).`;
    case "back_miss_net":
      return `La mayoría de tus fallos ante cortada van a la red (${n.net} de ${n.total}): falta elevar un poco más la bola.`;
    case "back_miss_out":
      return `La mayoría de tus fallos ante cortada se van largos o fuera (${n.out} de ${n.total}): cierra un poco el ángulo de pala.`;
    case "top_solid":
      return `Ante bola liftada respondes muy sólido bloqueando o contragolpeando: ganas ${n.won} de ${n.scored} puntos (${n.pct} %).`;
    case "top_miss_high":
      return `Te cuesta controlar la bola liftada: fallas ${n.miss} de ${n.total} (${n.miss_pct} %).`;
    default:
      return null;
  }
}

function SpinRow({
  title,
  countLabel,
  group,
  isBack,
  report,
  play,
}: {
  title: string;
  countLabel: string;
  group: SpinResponseGroup;
  isBack: boolean;
  report: MatchReport;
  play: Play;
}) {
  if (group.n < 5) return null;
  const known = group.top.n + group.back.n + group.miss.n;
  const denom = known > 0 ? known : group.n;

  const topLabel = isBack ? "La levantas" : "Bloqueo / topspin";
  const backLabel = isBack ? "La cortas de nuevo" : "La cortas";
  const topClip = isBack ? "Cortada · la levantas" : "Liftada · bloqueo / topspin";
  const backClip = isBack ? "Cortada · la cortas de nuevo" : "Liftada · la cortas";
  const missClip = isBack ? "Cortada · fallos" : "Liftada · fallos";

  const pushWon = group.pure_back_won;
  const pushScored = group.pure_back_scored;

  const fh = group.top.by_kind?.forehand ?? 0;
  const bh = group.top.by_kind?.backhand ?? 0;
  const kindHint = isBack && fh + bh > 0 ? `Der ${fh} / Rev ${bh}` : "";

  const missParts: [number, string][] = [];
  if (group.miss.net > 0) missParts.push([group.miss.net, "a la red"]);
  if (group.miss.out > 0) missParts.push([group.miss.out, "fuera"]);
  if (group.miss.no_touch > 0) missParts.push([group.miss.no_touch, "sin tocar"]);

  const watch = (clipTitle: string, ids: number[]) => {
    const list = byIndices(report, ids);
    if (list.length) play(clipTitle, list);
  };

  return (
    <div className="spin-resp-block">
      <div className="spin-resp-head">
        <strong>{title}</strong>
        <span className="muted small">{countLabel}</span>
      </div>
      <div className="spin-resp-bar" aria-hidden="true">
        {group.top.n > 0 && <i className="seg-top" style={{ flexGrow: group.top.n }} />}
        {group.back.n > 0 && <i className="seg-back" style={{ flexGrow: group.back.n }} />}
        {group.miss.n > 0 && <i className="seg-miss" style={{ flexGrow: group.miss.n }} />}
      </div>
      <div className="spin-resp-chips">
        <button
          type="button"
          className="spin-chip seg-top"
          disabled={!group.top.rallies.length}
          onClick={() => watch(topClip, group.top.rallies)}
        >
          <i className="dot" aria-hidden="true" />
          <span>
            <strong>{topLabel}</strong> {group.top.n} ({pct(group.top.n, denom)} %)
            {group.top.rallies_scored >= 3 && (
              <span className="muted">
                {" · "}
                {`ganas ${group.top.rallies_won}/${group.top.rallies_scored} (${pct(group.top.rallies_won, group.top.rallies_scored)} %)`}
              </span>
            )}
            {kindHint && (
              <span className="muted">
                {" · "}
                {kindHint}
              </span>
            )}
          </span>
        </button>

        <button
          type="button"
          className="spin-chip seg-back"
          disabled={!group.back.rallies.length}
          onClick={() => watch(backClip, group.back.rallies)}
        >
          <i className="dot" aria-hidden="true" />
          <span>
            <strong>{backLabel}</strong> {group.back.n} ({pct(group.back.n, denom)} %)
            {pushScored >= 3 && (
              <span className="muted">
                {" · "}
                {`ganas ${pushWon}/${pushScored} (${pct(pushWon, pushScored)} %)`}
              </span>
            )}
          </span>
        </button>

        <button
          type="button"
          className="spin-chip seg-miss"
          disabled={!group.miss.rallies.length}
          onClick={() => watch(missClip, group.miss.rallies)}
        >
          <i className="dot" aria-hidden="true" />
          <span>
            <strong>Fallas</strong> {group.miss.n} ({pct(group.miss.n, denom)} %)
            {missParts.map(([count, label], i) => (
              <span key={i} className="muted">
                {" · "}
                {count} {label}
              </span>
            ))}
          </span>
        </button>
      </div>
    </div>
  );
}

/** How the player answers incoming backspin (lift vs push vs miss) and topspin, with clips. */
export function SpinResponse({ report, play }: { report: MatchReport; play: Play }) {
  const [pinned, setPinned] = useState<Record<string, boolean>>({});
  const [pinBusy, setPinBusy] = useState<string | null>(null);
  const [pinError, setPinError] = useState<string | null>(null);

  const sr = report.spin_response;
  if (!sr) return null;
  const hasBack = sr.vs_back.n >= 5;
  const hasTop = sr.vs_top.n >= 5;
  if (!hasBack && !hasTop) return null;

  async function trainPattern(patternId: string) {
    setPinBusy(patternId);
    setPinError(null);
    try {
      await api.pinCoachDrill(patternId, undefined, language);
      setPinned(prev => ({ ...prev, [patternId]: true }));
    } catch (e) {
      setPinError(e instanceof ApiError ? e.message : "No se pudo añadir al plan.");
    } finally {
      setPinBusy(null);
    }
  }

  const renderedNotes = sr.notes.flatMap(n => {
    const text = noteText(n);
    if (!text) return [];
    const pattern: string | undefined = NOTE_DRILL_PATTERN[n.id];
    return [{ note: n, text, pattern }];
  });

  return (
    <div className="spin-resp">
      <h3>Cómo respondes al efecto</h3>
      <SpinRow
        title="Ante bola cortada"
        countLabel={`${sr.vs_back.n} bolas`}
        group={sr.vs_back}
        isBack={true}
        report={report}
        play={play}
      />
      <SpinRow
        title="Ante bola liftada"
        countLabel={`${sr.vs_top.n} bolas`}
        group={sr.vs_top}
        isBack={false}
        report={report}
        play={play}
      />
      {renderedNotes.length > 0 && (
        <div className="spin-resp-notes">
          {renderedNotes.map(({ note, text, pattern }, i) => (
            <div key={`${note.id}-${i}`} className="spin-note-row">
              <p>{text}</p>
              {pattern && (
                <button
                  type="button"
                  className="link small spin-note-train"
                  disabled={pinBusy === pattern || Boolean(pinned[pattern])}
                  onClick={() => trainPattern(pattern)}
                >
                  {pinned[pattern] ? "En tu plan ✓" : "+ Entrenar esto"}
                </button>
              )}
            </div>
          ))}
          {pinError && <p className="error small">{pinError}</p>}
        </div>
      )}
      <p className="muted small">
        Toca cualquier respuesta para ver esos clips. El % de puntos ganados cuenta jugadas únicas.
      </p>
    </div>
  );
}
