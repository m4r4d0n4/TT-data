import type { ReactNode } from "react";

/** A place of the court: cm from your left, and past the net (negative on your half). */
export type Spot = [number, number];
export const WIDTH = 152.5, DEPTH = 137, SIDE = 62, BACK = 88;
/** The net is drawn higher than it is, so that the balls that hit it can be seen. */
export const NET_DRAWN = 30;

const W = 360, H = 470, ZOOM = 1063, MIDDLE = 254;
// A camera behind you and above, looking at the net.
const BEHIND = 480, ABOVE = 760, AHEAD = .526, DOWN = .851;

/** Where a place of the court is in the drawing; what is too far stays at the edge. */
export function project([x, past]: Spot, height = 0): Spot {
  const away = past + BEHIND, below = ABOVE - height;
  const depth = away*AHEAD + below*DOWN, up = away*DOWN - below*AHEAD;
  return [Math.min(W-9, Math.max(9, W/2 + (x - WIDTH/2)/depth*ZOOM)), Math.min(H-9, Math.max(9, MIDDLE - up/depth*ZOOM))];
}
export const area = (corners: Spot[]) => corners.map(c => project(c).map(n => n.toFixed(1)).join(",")).join(" ");
export const where = (spot: Spot) => { const [x, y] = project(spot); return {x, y}; };
/** One of the nine zones of a half, by column and by row from the net. */
export const cell = (c: number, r: number): Spot[] => [[c,r],[c+1,r],[c+1,r+1],[c,r+1]]
  .map(([a, b]) => [a*WIDTH/3, b*DEPTH/3]);

export function Cross({at: [x, y]}: { at: Spot }) {
  const d = `M${x-4} ${y-4}l8 8m0 -8l-8 8`;
  return <g className="cross"><path d={d} className="halo"/><path d={d}/></g>;
}

function Person({at, size, on, name}: { at: Spot; size: number; on: boolean; name: string }) {
  const [x, y] = project(at);
  return <g className={on ? "person on" : "person"} transform={`translate(${x} ${y}) scale(${size})`}>
    <circle cx="0" cy="-52" r="7.5" stroke="none"/>
    <path d="M-9 -41Q0 -45 9 -41L7 -18H-7Z" strokeWidth="2" strokeLinejoin="round"/>
    <path d="M-4 -18L-8 0M4 -18L8 0M-9 -39L-15 -25M9 -39L18 -31L24 -39" fill="none" strokeWidth="5" strokeLinecap="round"/>
    <ellipse cx="28" cy="-46" rx="6" ry="7.5" transform="rotate(25 28 -46)" fill={on ? "#c0392b" : undefined} stroke="none"/>
    <text x="38" y="-20">{name}</text>
  </g>;
}

/** The whole table seen from behind you, with both players, the net, and room for the balls that go out. */
export function Court({hitter, label, children, net}: {
  hitter: "me" | "rival"; label: string; children: ReactNode; net?: ReactNode;
}) {
  const line = (a: Spot, b: Spot) => `M${project(a).join(" ")}L${project(b).join(" ")}`;
  const post = 14, left = -post, right = WIDTH + post;
  const top = (x: number) => project([x, 0], NET_DRAWN), foot = (x: number) => project([x, 0]);
  const strings = Array.from({length: 23}, (_, i) => left + (right-left)*i/22);
  return <svg className="balls" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
    <rect width={W} height={H} rx="12" className="floor"/>
    <Person at={[WIDTH/2, DEPTH+34]} size={.8} on={hitter === "rival"} name="Rival"/>
    <polygon points={area([[0,-DEPTH],[WIDTH,-DEPTH],[WIDTH,DEPTH],[0,DEPTH]])} className="surface"/>
    <path d={line([WIDTH/2,-DEPTH],[WIDTH/2,DEPTH])} className="line"/>
    <Person at={[WIDTH/2, -DEPTH-84]} size={1.1} on={hitter === "me"} name="Tú"/>
    {children}
    <polygon points={[foot(left),top(left),top(right),foot(right)].map(p => p.join(",")).join(" ")} className="net"/>
    <path d={strings.map(x => `M${foot(x).join(" ")}L${top(x).join(" ")}`).join("")} className="net"/>
    <path d={`M${top(left).join(" ")}L${top(right).join(" ")}`} className="tape"/>
    {net}
  </svg>;
}
