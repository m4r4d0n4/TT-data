import type { MatchReport, OpeningBucket, ReportRally } from "../api/client";

type Play = (title: string, rallies: ReportRally[]) => void;

const FEW = 8;
const SPIN_MIN_COVERAGE = 0.7;

function ralliesFrom(report: MatchReport, ids: number[]): ReportRally[] {
  return [...ids].sort((a, b) => a - b).map(i => report.rallies[i]).filter(Boolean);
}

function BucketRow({
  name,
  bucket,
  report,
  play,
  showErrors = false,
}: {
  name: string;
  bucket: OpeningBucket;
  report: MatchReport;
  play: Play;
  showErrors?: boolean;
}) {
  if (!bucket.n) return null;
  const won = ralliesFrom(report, bucket.won_rallies);
  const lost = ralliesFrom(report, bucket.lost_rallies);
  const errCount = bucket.errors ?? 0;
  const errs = showErrors && bucket.error_rallies ? ralliesFrom(report, bucket.error_rallies) : [];
  return (
    <div className="duel">
      <div>
        {name}{" "}
        <span className="muted small">
          {`ganas ${bucket.won} de ${bucket.n}${bucket.n < FEW ? " · son pocos" : ""}`}
          {showErrors && errCount > 0 && (
            <>
              {" · "}
              <button
                type="button"
                className="link"
                disabled={!errs.length}
                onClick={() => play(`${name} · fallos`, errs)}
              >
                {errCount === 1 ? "1 fallo" : `${errCount} fallos`}
              </button>
            </>
          )}
        </span>
      </div>
      <button
        disabled={!won.length}
        aria-label={`Ver los ${won.length} puntos ganados: ${name}`}
        onClick={() => play(`${name} · ganados`, won)}
      >
        {bucket.won}
      </button>
      <div className="duel-bar" aria-hidden="true">
        {bucket.won > 0 && <i className="won" style={{ flexGrow: bucket.won }} />}
        {bucket.n - bucket.won > 0 && <i className="lost" style={{ flexGrow: bucket.n - bucket.won }} />}
      </div>
      <button
        disabled={!lost.length}
        aria-label={`Ver los ${lost.length} puntos perdidos: ${name}`}
        onClick={() => play(`${name} · perdidos`, lost)}
      >
        {bucket.n - bucket.won}
      </button>
    </div>
  );
}

/** Serve, receive & 3rd ball: compact 3-row summary in Overview, full breakdown in Detail. */
export function Opening({
  report,
  detail,
  play,
}: {
  report: MatchReport;
  detail: boolean;
  play: Play;
}) {
  const op = report.opening;
  if (!op) return null;
  const { serve, receive, third } = op;
  if (!serve.n && !receive.n) return null;

  if (!detail) {
    const shortS = serve.by_depth.short;
    const longS = serve.by_depth.long;
    const directWon = ralliesFrom(report, serve.direct_won.rallies);
    const faults = ralliesFrom(report, serve.faults.rallies);
    const recErrs = ralliesFrom(report, receive.direct_errors.rallies);
    const thirdErrs = ralliesFrom(report, third.error_rallies ?? []);
    const thirdWon = ralliesFrom(report, third.won_rallies);

    return (
      <section className="opening-summary" aria-labelledby="opening-summary-heading">
        <h4 id="opening-summary-heading">Saque, resto y 3.ª bola</h4>

        {serve.n > 0 && (
          <div className="opening-row">
            <div className="opening-label">Tu saque</div>
            <div className="opening-chips">
              {shortS.n > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    play(
                      "Saque corto",
                      ralliesFrom(report, [...shortS.won_rallies, ...shortS.lost_rallies]),
                    )
                  }
                >
                  {`Corto ${shortS.won}/${shortS.n}`}
                </button>
              )}
              {longS.n > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    play(
                      "Saque largo",
                      ralliesFrom(report, [...longS.won_rallies, ...longS.lost_rallies]),
                    )
                  }
                >
                  {`Largo ${longS.won}/${longS.n}`}
                </button>
              )}
              {!shortS.n && !longS.n && (
                <button
                  type="button"
                  onClick={() =>
                    play("Sacas tú", ralliesFrom(report, [...serve.won_rallies, ...serve.lost_rallies]))
                  }
                >
                  {`Ganas ${serve.won}/${serve.n}`}
                </button>
              )}
              {serve.direct_won.n > 0 && (
                <button type="button" className="good-chip" onClick={() => play("Saques directos", directWon)}>
                  {`${serve.direct_won.n} ${serve.direct_won.n === 1 ? "directo" : "directos"}`}
                </button>
              )}
              {serve.faults.n > 0 && (
                <button type="button" className="warn-chip" onClick={() => play("Faltas de saque", faults)}>
                  {`${serve.faults.n} ${serve.faults.n === 1 ? "falta" : "faltas"}`}
                </button>
              )}
            </div>
          </div>
        )}

        {receive.n > 0 && (
          <div className="opening-row">
            <div className="opening-label">Tu resto</div>
            <div className="opening-chips">
              <button
                type="button"
                onClick={() => play("Saca el rival · ganados", ralliesFrom(report, receive.won_rallies))}
              >
                {`Ganas ${receive.won}/${receive.n}`}
              </button>
              {op.has_shots && (
                <button
                  type="button"
                  className={receive.direct_errors.n >= 4 ? "warn-chip" : ""}
                  disabled={!recErrs.length}
                  onClick={() => play("Fallos directos al resto", recErrs)}
                >
                  {`${receive.direct_errors.n} ${receive.direct_errors.n === 1 ? "fallo directo" : "fallos directos"}`}
                </button>
              )}
            </div>
          </div>
        )}

        {third.n > 0 && (
          <div className="opening-row">
            <div className="opening-label">Tu 3.ª bola</div>
            <div className="opening-chips">
              <button
                type="button"
                disabled={!thirdWon.length}
                onClick={() => play("3.ª bola · ganados", thirdWon)}
              >
                {`Ganas ${third.won}/${third.n}`}
              </button>
              <button
                type="button"
                className={(third.errors ?? 0) >= 4 ? "warn-chip" : ""}
                disabled={!thirdErrs.length}
                onClick={() => play("3.ª bola · fallos", thirdErrs)}
              >
                {`${third.errors ?? 0} ${(third.errors ?? 0) === 1 ? "fallo" : "fallos"}`}
              </button>
            </div>
          </div>
        )}
      </section>
    );
  }

  // Detail mode (inside «Puntos»): full tactical breakdown by serve, receive and 3rd ball.
  if (!op.has_shots) return null;

  const hasServeCol =
    serve.by_col.left.n + serve.by_col.center.n + serve.by_col.right.n > 0;
  const hasServeSpin = serve.spin_coverage >= SPIN_MIN_COVERAGE;
  const hasRecSpin = receive.spin_coverage >= SPIN_MIN_COVERAGE;
  const hasThirdSpin = third.spin_coverage >= SPIN_MIN_COVERAGE;

  return (
    <div className="opening-detail">
      {serve.n > 0 && (
        <>
          <h4>Tu saque en detalle</h4>
          <BucketRow name="Saque corto" bucket={serve.by_depth.short} report={report} play={play} />
          <BucketRow name="Saque largo" bucket={serve.by_depth.long} report={report} play={play} />
          {hasServeCol && (
            <>
              <BucketRow name="Saque a la izquierda" bucket={serve.by_col.left} report={report} play={play} />
              <BucketRow name="Saque al centro" bucket={serve.by_col.center} report={report} play={play} />
              <BucketRow name="Saque a la derecha" bucket={serve.by_col.right} report={report} play={play} />
            </>
          )}
          {hasServeSpin && (
            <>
              <BucketRow name="Saque cortado" bucket={serve.by_spin.back} report={report} play={play} />
              <BucketRow name="Saque liftado" bucket={serve.by_spin.top} report={report} play={play} />
            </>
          )}
          {(serve.direct_won.n > 0 || serve.faults.n > 0) && (
            <div className="opening-chips detail-chips">
              {serve.direct_won.n > 0 && (
                <button
                  type="button"
                  className="good-chip"
                  onClick={() => play("Saques directos", ralliesFrom(report, serve.direct_won.rallies))}
                >
                  {`${serve.direct_won.n} ${serve.direct_won.n === 1 ? "saque directo" : "saques directos"}`}
                </button>
              )}
              {serve.faults.n > 0 && (
                <button
                  type="button"
                  className="warn-chip"
                  onClick={() => play("Faltas de saque", ralliesFrom(report, serve.faults.rallies))}
                >
                  {`${serve.faults.n} ${serve.faults.n === 1 ? "falta de saque" : "faltas de saque"}`}
                </button>
              )}
            </div>
          )}
        </>
      )}

      {receive.n > 0 && (
        <>
          <h4>Tu resto en detalle</h4>
          <BucketRow
            name="Contra saque corto"
            bucket={receive.vs_depth.short}
            report={report}
            play={play}
            showErrors
          />
          <BucketRow
            name="Contra saque largo"
            bucket={receive.vs_depth.long}
            report={report}
            play={play}
            showErrors
          />
          {hasRecSpin && (
            <>
              <BucketRow
                name="Contra saque cortado"
                bucket={receive.vs_spin.back}
                report={report}
                play={play}
                showErrors
              />
              <BucketRow
                name="Contra saque liftado"
                bucket={receive.vs_spin.top}
                report={report}
                play={play}
                showErrors
              />
            </>
          )}
          <BucketRow name="Tu resto corto" bucket={receive.return_depth.short} report={report} play={play} />
          <BucketRow name="Tu resto largo" bucket={receive.return_depth.long} report={report} play={play} />
        </>
      )}

      {third.n > 0 && (
        <>
          <h4>Tu 3.ª bola en detalle</h4>
          <BucketRow name="3.ª bola de derecha" bucket={third.by_kind.forehand} report={report} play={play} showErrors />
          <BucketRow name="3.ª bola de revés" bucket={third.by_kind.backhand} report={report} play={play} showErrors />
          {hasThirdSpin && (
            <>
              <BucketRow name="3.ª bola atacada (liftada)" bucket={third.by_spin.top} report={report} play={play} showErrors />
              <BucketRow name="3.ª bola controlada (cortada)" bucket={third.by_spin.back} report={report} play={play} showErrors />
            </>
          )}
          <BucketRow name="Tras resto corto rival" bucket={third.by_came.short} report={report} play={play} showErrors />
          <BucketRow name="Tras resto largo rival" bucket={third.by_came.long} report={report} play={play} showErrors />
        </>
      )}
    </div>
  );
}
