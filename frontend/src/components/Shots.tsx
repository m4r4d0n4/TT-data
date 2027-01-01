import { useState } from "react";
import { Court, Cross, area, cell, project, where, BACK, DEPTH, NET_DRAWN, SIDE, WIDTH, type Spot } from "./Court";
import { strokeNames, type MatchReport, type ReportRally, type Shot } from "../api/client";
import { analyzeBallTypes, cellOf, columns, rows } from "../util/ballTypes";

type Play = (title: string, rallies: ReportRally[]) => void;

const FEW = 4;
// One red, from light (few missed) to dark (most of them), with the ink that reads on each step.
const ramp = [["#fbe3dc","#14181c"],["#f5bda9","#14181c"],["#e88d70","#14181c"],["#c5502f","#fff"],["#8a2c14","#fff"]];

export { cellOf };
const percent = (a: number, b: number) => `${Math.round(100*a/b)} %`;

function rallies(report: MatchReport, shots: Shot[]) {
  return [...new Set(shots.map(s => s.rally))].map(i => report.rallies[i]);
}

const inside = (s: Shot) => s.ends === "in", toNet = (s: Shot) => s.ends === "net", isOut = (s: Shot) => s.ends === "out";
const SIDE_ZONES = [["left","izquierda"],["right","derecha"]] as const;

/** Where every ball goes: on the table, to the net or out. You are always at the bottom. */
export function BallMap({report, shots, play}: { report: MatchReport; shots: Shot[]; play: Play }) {
  const [mine, setMine] = useState(true);
  const [kind, setKind] = useState<Shot["kind"]>(null);
  const chosen = shots.filter(s => s.mine === mine && s.ends && (!kind || s.kind === kind));
  const landed = chosen.filter(s => s.land), lost = chosen.filter(s => s.miss);
  const unplaced = chosen.filter(s => !inside(s) && !s.miss).length;
  // What a hitter sees, on a court drawn from your end.
  const place = ([x, past]: Spot): Spot => mine ? [x, past] : [WIDTH - x, -past];
  const onTable = ([x, past]: Spot): Spot => [Math.min(WIDTH-2, Math.max(2, x)), Math.min(DEPTH-2, Math.max(mine ? 22 : 4, past))];
  const show = (title: string, list: Shot[]) => list.length && play(title, rallies(report, list));
  const half = mine ? 1 : -1;
  const wide = (side: "left" | "right") => lost.filter(s => isOut(s) && s.miss![1] <= DEPTH
    && (place(s.miss!)[0] < 0) === (side === "left"));
  const long = lost.filter(s => isOut(s) && s.miss![1] > DEPTH);
  const counts: { text: string; at: Spot }[] = [];
  const zone = (name: string, title: string, list: Shot[], corners: Spot[], at: Spot) => {
    if (list.length) counts.push({text: `${name} ${list.length}`, at});
    return <g key={title} className={list.length ? "pick" : ""} onClick={() => show(title, list)}>
      <polygon points={area(corners)} className="cell"/>
    </g>;
  };
  const net = lost.filter(toNet), [labelX, labelY] = project([WIDTH + 24, 0], 8);
  return <>
    <h3>Dónde van las bolas</h3>
    <div className="choices two" role="group" aria-label="De quién son las bolas">
      <button aria-pressed={mine} onClick={() => setMine(true)}>Tus bolas</button>
      <button aria-pressed={!mine} onClick={() => setMine(false)}>Bolas del rival</button>
    </div>
    <div className="choices four" role="group" aria-label="Qué golpe">
      <button aria-pressed={!kind} onClick={() => setKind(null)}>Todas</button>
      {(["serve","forehand","backhand"] as const).map(k =>
        <button key={k} aria-pressed={kind === k} onClick={() => setKind(k)}>{strokeNames[k]}</button>)}
    </div>
    <div className="fates">
      {([["Dentro",inside,"in"],["A la red",toNet,"bad"],["Fuera",isOut,"bad"]] as const).map(([name, test, look]) => {
        const list = chosen.filter(test);
        return <button key={name} className={look} disabled={!list.length} onClick={() => show(name, list)}>
          <strong>{list.length}</strong><span>{name}</span>
          <span className="muted small">{chosen.length ? percent(list.length, chosen.length) : "–"}</span></button>;
      })}
    </div>
    <Court hitter={mine ? "me" : "rival"} label={mine ? "Mesa entera con tus bolas: dentro, a la red y fuera"
      : "Mesa entera con las bolas del rival: dentro, a la red y fuera"} net={<>
      {net.map(s => <Cross key={s.time} at={project([place(s.miss!)[0], 0], NET_DRAWN*.55)}/>)}
      {net.length > 0 && <g className="pick" onClick={() => show("A la red", net)}>
        <rect x={labelX-6} y={labelY-14} width="66" height="26" fill="transparent"/>
        <text x={labelX} y={labelY+4} className="count">{`Red ${net.length}`}</text></g>}
    </>}>
      {SIDE_ZONES.map(([side, name]) => {
        const x = side === "left" ? [-SIDE, 0] : [WIDTH, WIDTH + SIDE];
        return zone("Fuera", `Fuera por la ${name}`, wide(side),
          [[x[0],0],[x[1],0],[x[1],half*DEPTH],[x[0],half*DEPTH]], [(x[0]+x[1])/2, half*DEPTH*.36]);
      })}
      {zone("Largas", "Largas", long, [[-SIDE,half*DEPTH],[WIDTH+SIDE,half*DEPTH],
        [WIDTH+SIDE,half*(DEPTH+BACK)],[-SIDE,half*(DEPTH+BACK)]], [-SIDE*.45, half*(DEPTH+BACK*.86)])}
      {[0,1,2].flatMap(c => [0,1,2].map(r => {
        const here = landed.filter(s => { const [a,b] = cellOf(s.land!); return a === c && b === r; });
        return <g key={`${c}-${r}`} className={here.length ? "pick" : ""}
          onClick={() => show(`Bola ${rows[r]} ${columns[c]}`, here)}>
          <polygon points={area(cell(c, r).map(place))} className="cell"/></g>;
      }))}
      {landed.map(s => { const [x, y] = project(place(onTable(s.land!)));
        return <circle key={s.time} cx={x} cy={y} r="4.5" className={s.guess ? "guess" : "seen"}/>; })}
      {lost.filter(isOut).map(s => <Cross key={s.time} at={project(place(s.miss!))}/>)}
      {counts.map(c => <text key={c.at.join()} {...where(c.at)} textAnchor="middle" className="count">{c.text}</text>)}
    </Court>
    <p className="legend small"><span><i className="dot"/>Dentro</span><span><i className="dot hollow"/>Dentro, sitio calculado</span>
      <span><i className="x">×</i>Fallada</span></p>
    <p className="muted small">Tú siempre estás abajo. Toca una zona para ver esas jugadas.{unplaced > 0 &&
      <>{" "}{unplaced === 1
        ? "Hay 1 fallada sin dibujar: no se ve bien por dónde se fue."
        : `Hay ${unplaced} falladas sin dibujar: no se ve bien por dónde se fueron.`}</>}</p>
  </>;
}

export type Faced = { ball: Shot; how: "back" | "net" | "out" | "none" };

/** Every ball of the rival that had to be returned, and what happened to it. */
export function facedBy(shots: Shot[]): Faced[] {
  return shots.flatMap((ball, i): Faced[] => {
    if (ball.mine || !ball.land) return [];
    const next = shots[i+1];
    if (!next || next.rally !== ball.rally || !next.mine)
      return ball.last && ball.ends === "in" ? [{ball, how: "none"}] : [];
    return [{ball, how: next.ends === "net" || next.ends === "out" ? next.ends : "back"}];
  });
}

function Bar({name, part, all, play}: { name: string; part: number; all: number; play: () => void }) {
  return <button className="missbar" disabled={!part} onClick={play}>
    <span>{name}</span><i aria-hidden="true"><b style={{width: `${all ? 100*part/all : 0}%`}}/></i>
    <span className="n">{part} de {all}</span>
  </button>;
}

/** Which balls of the rival are missed the most, and how. */
export function Misses({report, shots, play}: { report: MatchReport; shots: Shot[]; play: Play }) {
  const faced = facedBy(shots), missed = faced.filter(f => f.how !== "back");
  if (faced.length < 10) return null;
  const mirrored = (s: Shot): Spot => [WIDTH - s.land![0], s.land![1]];
  const cells = [0,1,2].flatMap(c => [0,1,2].map(r => {
    const here = faced.filter(f => { const [a,b] = cellOf(mirrored(f.ball)); return a === c && b === r; });
    return {c, r, all: here.length, missed: here.filter(f => f.how !== "back")};
  }));
  const worst = cells.filter(c => c.all >= 5 && c.missed.length > 1)
    .sort((a,b) => b.missed.length/b.all - a.missed.length/a.all)[0];
  const top = Math.max(.01, ...cells.filter(c => c.all >= FEW).map(c => c.missed.length/c.all));
  const show = (title: string, list: Faced[]) => play(title, rallies(report, list.map(f => f.ball)));
  const strokes = shots.filter(s => s.mine);
  const speed = (kind: Shot["kind"], own: boolean) => {
    const all = shots.filter(s => s.mine === own && s.kind === kind && s.speed).map(s => s.speed!).sort((a,b) => a-b);
    return all.length >= 5 ? all[Math.floor(all.length/2)] : null;
  };
  const types = analyzeBallTypes(
    faced.map(f => ({
      ...f,
      kind: f.ball.kind,
      land: f.ball.land!,
      speed: f.ball.speed,
      spin: f.ball.spin,
    })),
  );
  const hasBeta = types.bySpin.length > 0 || types.byPace.length > 0;
  return <>
    <h3>Qué bolas fallas más</h3>
    {worst && <p>La que más te cuesta: <strong>{rows[worst.r]} {columns[worst.c]}</strong>.{" "}
      Fallas {worst.missed.length} de {worst.all}.</p>}
    <details className="more">
      <summary>Ver mapa de fallos por zona</summary>
      <Court hitter="rival" label="Tu mitad de la mesa: qué parte fallas en cada zona">
        {cells.map(({c, r, all, missed: bad}) => {
          const share = all ? bad.length/all : 0, enough = all >= FEW;
          const [fill, ink] = enough ? ramp[Math.min(4, Math.max(0, Math.floor(share/top*5-1e-9)))] : ["#f1f3f4","#626b75"];
          const corners = cell(c, r).map(([x, d]): Spot => [x, -d]);
          const [x, y] = project([(c+.5)*WIDTH/3, -(r+.5)*DEPTH/3]);
          return <g key={`${c}-${r}`} className={bad.length ? "pick" : ""}
            onClick={() => bad.length && show(`Fallos con bola ${rows[r]} ${columns[c]}`, bad)}>
            <polygon points={area(corners)} fill={fill} stroke="#fff" strokeWidth="2"/>
            <text x={x} y={y+2} textAnchor="middle" className="big" style={{fill: ink}}>
              {enough ? percent(bad.length, all) : "–"}</text>
            <text x={x} y={y+16} textAnchor="middle" style={{fill: ink}}>{`${bad.length} de ${all}`}</text>
          </g>;
        })}
      </Court>
      <p className="muted small">Según dónde bota la bola del rival en tu lado. Toca una zona para ver esos fallos.</p>
    </details>
    <h4>Cómo los pierdes</h4>
    {([["net","A la red"],["out","Fuera"],["none","No la devuelves"]] as const).map(([how, name]) => {
      const list = missed.filter(f => f.how === how);
      return <Bar key={how} name={name} part={list.length} all={missed.length} play={() => show(name, list)}/>;
    })}
    <h4>Con qué golpe</h4>
    {(["forehand","backhand"] as const).map(kind => {
      const all = strokes.filter(s => s.kind === kind), bad = all.filter(s => s.ends === "net" || s.ends === "out");
      const pace = speed(kind, true);
      return <div key={kind}><Bar name={strokeNames[kind]} part={bad.length} all={all.length}
        play={() => play(`Fallos de ${strokeNames[kind].toLowerCase()}`, rallies(report, bad))}/>
        {pace && <p className="muted small">Sale a unos {pace} km/h.</p>}</div>;
    })}
    {hasBeta && <>
      <h4>Por efecto y velocidad <span className="badge">beta</span></h4>
      {types.bySpin.map(b => <Bar key={b.key} name={b.label} part={b.missed.length} all={b.all.length}
        play={() => show(b.label, b.missed)}/>)}
      {types.byServeSpin.map(b => <Bar key={b.key} name={b.label} part={b.missed.length} all={b.all.length}
        play={() => show(b.label, b.missed)}/>)}
      {types.byPace.map(b => <Bar key={b.key} name={b.label} part={b.missed.length} all={b.all.length}
        play={() => show(b.label, b.missed)}/>)}
      {types.combos.length > 0 && <>
        <p className="muted small">Tipos de bola que más fallas en este partido:</p>
        {types.combos.map(b => <Bar key={b.key} name={b.label} part={b.missed.length} all={b.all.length}
          play={() => show(b.label, b.missed)}/>)}
      </>}
      <p className="muted small">Beta: efecto estimado por física 3D de vuelo, rebote y gesto del jugador (incluye saques). En un solo partido hay pocas bolas por tipo.</p>
    </>}
    <p className="muted small">Son estimaciones a partir de una sola cámara: fíate de las tendencias, no de cada número.</p>
  </>;
}
