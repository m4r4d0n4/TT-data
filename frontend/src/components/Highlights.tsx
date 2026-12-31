import { useState } from "react";
import { ApiError, api, type FocusItem, type MatchReport, type ReportRally } from "../api/client";
import { language } from "../i18n";

type Play = (title: string, rallies: ReportRally[]) => void;

const colName: Record<string, string> = {
  left: "a la izquierda",
  center: "al centro",
  right: "a la derecha",
};
const rowName: Record<string, string> = {
  short: "corta",
  mid: "media",
  long: "larga",
};

function ralliesFrom(report: MatchReport, ids: number[]): ReportRally[] {
  return ids.map(i => report.rallies[i]).filter(Boolean);
}

interface Copy {
  headline: string;
  detail: string;
  tip: string;
  clipTitle: string;
}

function focusCopy(item: FocusItem): Copy {
  const { id, losses, n, won, meta } = item;
  switch (id) {
    case "serve_long":
      return {
        headline: "Tu saque largo te cuesta puntos",
        detail: `Pierdes ${losses} de ${n} puntos cuando sacas largo.`,
        tip: "Alterna más saque corto o varía la colocación y el efecto del largo.",
        clipTitle: "Saque largo · perdidos",
      };
    case "serve_short":
      return {
        headline: "Tu saque corto está dejando bola cómoda",
        detail: `Pierdes ${losses} de ${n} puntos tras sacar corto.`,
        tip: "Busca un segundo bote más bajo y cercano a la red, o sorprende en largo.",
        clipTitle: "Saque corto · perdidos",
      };
    case "serve_faults":
      return {
        headline: "Regalas puntos con faltas de saque",
        detail: `Fallaste ${losses} de ${n} saques directamente.`,
        tip: "Asegura el contacto en los saques clave antes de buscar más efecto.",
        clipTitle: "Faltas de saque",
      };
    case "serve_overall":
      return {
        headline: "Con tu saque no llevas la iniciativa",
        detail: `Ganas ${won} de ${n} puntos cuando sacas tú.`,
        tip: "Prepara un saque con intención para atacar o controlar la 3.ª bola.",
        clipTitle: "Sacas tú · perdidos",
      };
    case "receive_direct_errors":
      return {
        headline: "Fallos directos al restar",
        detail: `Fallaste ${losses} de ${n} restos sin meter la bola.`,
        tip: "Lee antes el efecto de la pala rival y prioriza meter el resto seguro.",
        clipTitle: "Fallos directos al resto",
      };
    case "receive_err_vs_short":
      return {
        headline: "Te cuesta restar el saque corto",
        detail: `Fallaste ${losses} de ${n} restos contra saque corto.`,
        tip: "Entra más rápido con la pierna derecha bajo la mesa para cortar o flipar.",
        clipTitle: "Resto vs saque corto · fallos",
      };
    case "receive_err_vs_long":
      return {
        headline: "Te cuesta restar el saque largo",
        detail: `Fallaste ${losses} de ${n} restos contra saque largo.`,
        tip: "Guarda medio paso atrás en espera y asegura un resto profundo o topspin suave.",
        clipTitle: "Resto vs saque largo · fallos",
      };
    case "receive_vs_short":
      return {
        headline: "El saque corto rival te deja en desventaja",
        detail: `Pierdes ${losses} de ${n} puntos cuando el rival saca corto.`,
        tip: "Prueba a dejarla corta o empujar profundo al codo para evitar su 3.ª bola.",
        clipTitle: "Contra saque corto · perdidos",
      };
    case "receive_vs_long":
      return {
        headline: "El saque largo rival te hace daño",
        detail: `Pierdes ${losses} de ${n} puntos cuando el rival saca largo.`,
        tip: "Anticipa el saque rápido y devuélvelo con colocación o iniciativa.",
        clipTitle: "Contra saque largo · perdidos",
      };
    case "receive_err_vs_back":
      return {
        headline: "Fallos al restar saques cortados",
        detail: `Fallaste ${losses} de ${n} restos contra saque cortado.`,
        tip: "Abre un poco más el ángulo de la pala y acompaña hacia delante al cortar.",
        clipTitle: "Resto vs saque cortado · fallos",
      };
    case "receive_err_vs_top":
      return {
        headline: "Fallos al restar saques liftados",
        detail: `Fallaste ${losses} de ${n} restos contra saque liftado.`,
        tip: "Cierra el ángulo de la pala y bloquea o contrataca por encima de la bola.",
        clipTitle: "Resto vs saque liftado · fallos",
      };
    case "receive_return_long":
      return {
        headline: "Tus restos largos le dejan ataque fácil",
        detail: `Pierdes ${losses} de ${n} puntos cuando tu resto cae largo.`,
        tip: "Mete el resto largo más bajo y a las esquinas, o alterna dejadas cortas.",
        clipTitle: "Resto largo · perdidos",
      };
    case "receive_return_short":
      return {
        headline: "Tus restos cortos se quedan altos",
        detail: `Pierdes ${losses} de ${n} puntos cuando intentas restar corto.`,
        tip: "Amortigua la bola cerca del bote para que no suba por encima de la red.",
        clipTitle: "Resto corto · perdidos",
      };
    case "receive_overall":
      return {
        headline: "Al resto estás cediendo demasiados puntos",
        detail: `Ganas ${won} de ${n} puntos cuando saca el rival.`,
        tip: "Asegura el primer toque y neutraliza la 3.ª bola del rival.",
        clipTitle: "Saca el rival · perdidos",
      };
    case "third_errors":
      return {
        headline: "Fallas demasiadas terceras bolas",
        detail: `Fallaste ${losses} de ${n} terceras bolas tras tu saque.`,
        tip: "Ajusta los pies tras sacar y busca más margen antes de acelerar.",
        clipTitle: "3.ª bola · fallos",
      };
    case "third_forehand_errors":
      return {
        headline: "Fallos en 3.ª bola de derecha",
        detail: `Fallaste ${losses} de ${n} terceras bolas de derecha.`,
        tip: "Recupérate antes tras el saque para entrar equilibrado al ataque de derecha.",
        clipTitle: "3.ª bola de derecha · fallos",
      };
    case "third_backhand_errors":
      return {
        headline: "Fallos en 3.ª bola de revés",
        detail: `Fallaste ${losses} de ${n} terceras bolas de revés.`,
        tip: "Prioriza colocación y giro en el primer revés antes de buscar velocidad.",
        clipTitle: "3.ª bola de revés · fallos",
      };
    case "long_rallies":
      return {
        headline: "En peloteos largos se te escapan puntos",
        detail: `Pierdes ${losses} de ${n} puntos de 5 golpes o más.`,
        tip: "Mantén regularidad al centro-revés y espera una bola cómoda para cerrar.",
        clipTitle: "5 golpes o más · perdidos",
      };
    case "ball_zone": {
      const r = rowName[meta?.row ?? "long"] ?? "larga";
      const c = colName[meta?.col ?? "center"] ?? "al centro";
      return {
        headline: `Te cuesta la bola ${r} ${c}`,
        detail: `Fallas ${losses} de ${n} bolas del rival en esa zona.`,
        tip: "Entrena desplazamientos y ajuste de pala hacia esa zona en multibolas.",
        clipTitle: `Fallos con bola ${r} ${c}`,
      };
    }
    case "net_misses":
      return {
        headline: "La mayoría de tus fallos van a la red",
        detail: `${losses} de ${n} fallos se quedaron en la red.`,
        tip: "Levanta un poco más la bola ante efecto cortado y acompaña hacia arriba.",
        clipTitle: "A la red",
      };
    case "out_misses":
      return {
        headline: "La mayoría de tus fallos se van fuera",
        detail: `${losses} de ${n} fallos salieron largos o anchos.`,
        tip: "Cierra ligeramente la pala y busca más rotación para que la bola baje antes.",
        clipTitle: "Fuera",
      };
    case "stroke_forehand":
      return {
        headline: "Muchos fallos con la derecha",
        detail: `Fallaste ${losses} de ${n} derechas en el partido.`,
        tip: "Busca más seguridad en el primer ataque de derecha antes de apretar.",
        clipTitle: "Derecha · fallos",
      };
    case "stroke_backhand":
      return {
        headline: "Muchos fallos con el revés",
        detail: `Fallaste ${losses} de ${n} reveses en el partido.`,
        tip: "Compacta el gesto de revés y asegura la trayectoria sobre la mesa.",
        clipTitle: "Revés · fallos",
      };
    default:
      return {
        headline: "Punto a mejorar",
        detail: `${losses} de ${n} puntos perdidos.`,
        tip: "Revisa estos clips para detectar el patrón técnico.",
        clipTitle: "Puntos a revisar",
      };
  }
}

function strengthCopy(item: FocusItem): { text: string; clipTitle: string } {
  const { id, won, n } = item;
  switch (id) {
    case "serve_short":
      return { text: `Tu saque corto funciona: ganas ${won} de ${n}.`, clipTitle: "Saque corto · ganados" };
    case "serve_long":
      return { text: `Tu saque largo funciona: ganas ${won} de ${n}.`, clipTitle: "Saque largo · ganados" };
    case "serve_overall":
      return { text: `Con tu saque mandas: ganas ${won} de ${n}.`, clipTitle: "Sacas tú · ganados" };
    case "receive_overall":
      return { text: `Al resto mandas: ganas ${won} de ${n}.`, clipTitle: "Saca el rival · ganados" };
    case "third_attack":
      return { text: `Tu ataque en 3.ª bola decide: ganas ${won} de ${n}.`, clipTitle: "3.ª bola · ganados" };
    case "third_overall":
      return { text: `Controlas bien la 3.ª bola: ganas ${won} de ${n}.`, clipTitle: "3.ª bola · ganados" };
    case "long_rallies":
      return { text: `En peloteos largos mandas: ganas ${won} de ${n}.`, clipTitle: "5 golpes o más · ganados" };
    case "stroke_forehand":
      return { text: `Tu derecha entra casi siempre: ${won} de ${n}.`, clipTitle: "Derecha" };
    case "stroke_backhand":
      return { text: `Tu revés entra casi siempre: ${won} de ${n}.`, clipTitle: "Revés" };
    default:
      return { text: `Punto fuerte: ${won} de ${n}.`, clipTitle: "Puntos ganados" };
  }
}

/** Consumer-friendly «Qué mejorar primero»: 1 lead focus + up to 2 secondary + 1 strength. */
export function Highlights({ report, play }: { report: MatchReport; play: Play }) {
  const [pinned, setPinned] = useState<Record<string, boolean>>({});
  const [pinErr, setPinErr] = useState("");
  const status = report.focus_status;
  if (!status || status === "few_points") return null;

  async function pinToPlan(item: FocusItem) {
    const key = `${item.id}-${item.meta?.row ?? ""}-${item.meta?.col ?? ""}`;
    setPinned(p => ({ ...p, [key]: true }));
    setPinErr("");
    try {
      await api.pinCoachDrill(item.id, item.meta as Record<string, string> | undefined, language);
    } catch (e) {
      setPinned(p => ({ ...p, [key]: false }));
      setPinErr(e instanceof ApiError ? e.message : "No se pudo añadir al plan.");
    }
  }

  if (status === "no_score") {
    return (
      <section className="highlights focus-box" aria-labelledby="match-focus-heading">
        <h4 id="match-focus-heading">Qué mejorar primero</h4>
        <p className="muted small">Marca quién gana los puntos para ver qué mejorar primero.</p>
      </section>
    );
  }

  const focus = report.focus ?? [];
  const strength = report.strength ?? null;
  const [lead, ...rest] = focus;

  const strengthRallies = strength ? ralliesFrom(report, strength.rallies) : [];
  const strengthText = strength ? strengthCopy(strength) : null;

  return (
    <section className="highlights focus-box" aria-labelledby="match-focus-heading">
      <h4 id="match-focus-heading">Qué mejorar primero</h4>

      {lead ? (() => {
        const copy = focusCopy(lead);
        const clips = ralliesFrom(report, lead.rallies);
        return (
          <div className="focus-lead">
            <div className="focus-head">
              <strong>{copy.headline}</strong>
              {lead.confidence === "hint" && <span className="focus-hint">Indicio</span>}
            </div>
            <p className="focus-detail">{copy.detail}</p>
            <p className="muted small focus-tip">{copy.tip}</p>
            <div className="focus-lead-actions">
              {clips.length > 0 && (
                <button
                  type="button"
                  className="focus-watch"
                  onClick={() => play(copy.clipTitle, clips)}
                >
                  {`▶ Ver ${clips.length} ${clips.length === 1 ? "jugada" : "jugadas"}`}
                </button>
              )}
              <button
                type="button"
                className="focus-train"
                disabled={!!pinned[`${lead.id}-${lead.meta?.row ?? ""}-${lead.meta?.col ?? ""}`]}
                onClick={() => pinToPlan(lead)}
              >
                {pinned[`${lead.id}-${lead.meta?.row ?? ""}-${lead.meta?.col ?? ""}`]
                  ? "✓ En tu plan"
                  : "+ Entrenar esto"}
              </button>
            </div>
            {pinErr && <p className="error small">{pinErr}</p>}
          </div>
        );
      })() : (
        <p className="muted small">Sin un patrón claro de fallos: partido equilibrado.</p>
      )}

      {rest.length > 0 && (
        <ul className="focus-rest">
          {rest.map(item => {
            const copy = focusCopy(item);
            const clips = ralliesFrom(report, item.rallies);
            return (
              <li key={`${item.id}-${item.meta?.row ?? ""}-${item.meta?.col ?? ""}`}>
                <button disabled={!clips.length} onClick={() => play(copy.clipTitle, clips)}>
                  <i className="warn" aria-hidden="true" />
                  <span>
                    <strong>{copy.headline}</strong>
                    {" · "}
                    <span className="muted">{copy.detail}</span>
                    {item.confidence === "hint" && <span className="focus-hint">Indicio</span>}
                  </span>
                  <span className="muted" aria-hidden="true">›</span>
                </button>
              </li>
            );
          })}
        </ul>
      )}

      {strength && strengthText && strengthRallies.length > 0 && (
        <div className="focus-strength">
          <button onClick={() => play(strengthText.clipTitle, strengthRallies)}>
            <i className="good" aria-hidden="true" />
            <span>{strengthText.text}</span>
            <span className="muted" aria-hidden="true">›</span>
          </button>
        </div>
      )}
    </section>
  );
}
