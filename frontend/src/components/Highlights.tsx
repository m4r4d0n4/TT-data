import { strokeNames, type MatchReport, type ReportRally, type Shot } from "../api/client";
import { WIDTH, type Spot } from "./Court";
import { cellOf, facedBy } from "./Shots";

type Play = (title: string, rallies: ReportRally[]) => void;

interface Note {
  key: string;
  tone: "good" | "warn";
  text: string;
  title: string;
  rallies: ReportRally[];
}

const columns = ["a la izquierda", "al centro", "a la derecha"];
const rows = ["corta", "media", "larga"];

function uniqueRallies(report: MatchReport, shots: Shot[]): ReportRally[] {
  return [...new Set(shots.map(s => s.rally))].map(i => report.rallies[i]).filter(Boolean);
}

/** Up to four plain-language takeaways from the match, each clickable to watch those rallies. */
export function Highlights({ report, play }: { report: MatchReport; play: Play }) {
  const known = report.rallies.filter(r => r.winner === "me" || r.winner === "rival");
  if (known.length < 10) return null;

  const strengths: Note[] = [];
  const leaks: Note[] = [];

  const mineServe = known.filter(r => r.serving === true);
  if (mineServe.length >= 8) {
    const won = mineServe.filter(r => r.winner === "me");
    const rate = won.length / mineServe.length;
    if (rate >= 0.62) {
      strengths.push({
        key: "serve-good",
        tone: "good",
        text: `Tu saque funciona: ganas ${won.length} de ${mineServe.length}.`,
        title: "Sacas tú · ganados",
        rallies: won,
      });
    } else if (rate <= 0.4) {
      const lost = mineServe.filter(r => r.winner === "rival");
      leaks.push({
        key: "serve-bad",
        tone: "warn",
        text: `Con tu saque cedes puntos: ganas ${won.length} de ${mineServe.length}.`,
        title: "Sacas tú · perdidos",
        rallies: lost,
      });
    }
  }

  const rivalServe = known.filter(r => r.serving === false);
  if (rivalServe.length >= 8) {
    const won = rivalServe.filter(r => r.winner === "me");
    const rate = won.length / rivalServe.length;
    if (rate >= 0.58) {
      strengths.push({
        key: "return-good",
        tone: "good",
        text: `Al resto mandas: ganas ${won.length} de ${rivalServe.length}.`,
        title: "Saca el rival · ganados",
        rallies: won,
      });
    } else if (rate <= 0.38) {
      const lost = rivalServe.filter(r => r.winner === "rival");
      leaks.push({
        key: "return-bad",
        tone: "warn",
        text: `Al resto sufres: ganas ${won.length} de ${rivalServe.length}.`,
        title: "Saca el rival · perdidos",
        rallies: lost,
      });
    }
  }

  const longRallies = known.filter(r => r.phase === "long");
  if (longRallies.length >= 6) {
    const won = longRallies.filter(r => r.winner === "me");
    const rate = won.length / longRallies.length;
    if (rate >= 0.62) {
      strengths.push({
        key: "long-good",
        tone: "good",
        text: `En peloteos largos ganas ${won.length} de ${longRallies.length}.`,
        title: "5 golpes o más · ganados",
        rallies: won,
      });
    } else if (rate <= 0.35) {
      const lost = longRallies.filter(r => r.winner === "rival");
      leaks.push({
        key: "long-bad",
        tone: "warn",
        text: `En peloteos largos cedes puntos: ganas ${won.length} de ${longRallies.length}.`,
        title: "5 golpes o más · perdidos",
        rallies: lost,
      });
    }
  }

  if (report.shots?.length) {
    const faced = facedBy(report.shots);
    const mirrored = (s: Shot): Spot => [WIDTH - s.land![0], s.land![1]];
    const zones = [0, 1, 2].flatMap(c => [0, 1, 2].map(r => {
      const here = faced.filter(f => { const [a, b] = cellOf(mirrored(f.ball)); return a === c && b === r; });
      return { c, r, all: here.length, missed: here.filter(f => f.how !== "back") };
    }));
    const worst = zones
      .filter(z => z.all >= 5 && z.missed.length >= 2 && z.missed.length / z.all >= 0.35)
      .sort((a, b) => b.missed.length / b.all - a.missed.length / a.all)[0];
    if (worst) {
      leaks.unshift({
        key: "worst-zone",
        tone: "warn",
        text: `Te cuesta la bola ${rows[worst.r]} ${columns[worst.c]}: fallas ${worst.missed.length} de ${worst.all}.`,
        title: `Fallos con bola ${rows[worst.r]} ${columns[worst.c]}`,
        rallies: uniqueRallies(report, worst.missed.map(f => f.ball)),
      });
    }

    const myShots = report.shots.filter(s => s.mine && s.ends);
    const netMisses = myShots.filter(s => s.ends === "net");
    const outMisses = myShots.filter(s => s.ends === "out");
    const totalMisses = netMisses.length + outMisses.length;
    if (totalMisses >= 6) {
      if (netMisses.length / totalMisses >= 0.6) {
        leaks.push({
          key: "net-bias",
          tone: "warn",
          text: `La mayoría de tus fallos van a la red: ${netMisses.length} de ${totalMisses}.`,
          title: "A la red",
          rallies: uniqueRallies(report, netMisses),
        });
      } else if (outMisses.length / totalMisses >= 0.6) {
        leaks.push({
          key: "out-bias",
          tone: "warn",
          text: `La mayoría de tus fallos se van fuera: ${outMisses.length} de ${totalMisses}.`,
          title: "Fuera",
          rallies: uniqueRallies(report, outMisses),
        });
      }
    }

    const strokeStats = (["forehand", "backhand"] as const)
      .map(kind => {
        const all = myShots.filter(s => s.kind === kind);
        const bad = all.filter(s => s.ends === "net" || s.ends === "out");
        return { kind, all, bad, rate: all.length ? bad.length / all.length : 0 };
      })
      .filter(s => s.all.length >= 8);

    const bestStroke = [...strokeStats]
      .filter(s => s.rate <= 0.22)
      .sort((a, b) => a.rate - b.rate)[0];
    if (bestStroke) {
      const made = bestStroke.all.filter(s => s.ends === "in");
      strengths.push({
        key: `good-${bestStroke.kind}`,
        tone: "good",
        text: `Tu ${strokeNames[bestStroke.kind].toLowerCase()} entra casi siempre: ${made.length} de ${bestStroke.all.length}.`,
        title: strokeNames[bestStroke.kind],
        rallies: uniqueRallies(report, made),
      });
    }
  }

  const items = [...leaks.slice(0, 2), ...strengths.slice(0, 2)];
  if (!items.length) return null;

  return <section className="highlights" aria-labelledby="match-highlights-heading">
    <h4 id="match-highlights-heading">Lo clave del partido</h4>
    <ul>{items.map(item => (
      <li key={item.key}>
        <button disabled={!item.rallies.length} onClick={() => play(item.title, item.rallies)}>
          <i className={item.tone} aria-hidden="true"/>
          <span>{item.text}</span>
          <span className="muted" aria-hidden="true">›</span>
        </button>
      </li>
    ))}</ul>
  </section>;
}
