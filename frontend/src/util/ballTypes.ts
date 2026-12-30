import type { Spin } from "../api/client";
import { DEPTH, WIDTH, type Spot } from "../components/Court";

export interface ReceivedBall {
  kind?: "serve" | "forehand" | "backhand" | null;
  land: Spot;
  speed: number | null;
  spin?: Spin | null;
  how: "back" | "net" | "out" | "none";
}

export interface BallBucket<T extends ReceivedBall> {
  key: string;
  label: string;
  all: T[];
  missed: T[];
  medianSpeed: number | null;
}

export interface BallTypeSummary<T extends ReceivedBall> {
  medianSpeed: number | null;
  bySpin: BallBucket<T>[];
  byServeSpin: BallBucket<T>[];
  byPace: BallBucket<T>[];
  combos: BallBucket<T>[];
}

export const columns = ["a la izquierda", "al centro", "a la derecha"];
export const rows = ["corta", "media", "larga"];

export function cellOf([x, d]: Spot) {
  return [
    Math.min(2, Math.max(0, Math.floor(x / (WIDTH / 3)))),
    Math.min(2, Math.max(0, Math.floor(d / (DEPTH / 3)))),
  ] as const;
}

function median(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/** Group received opponent balls by spin, serve spin, speed and (spin + pace + zone) combos. */
export function analyzeBallTypes<T extends ReceivedBall>(
  items: T[],
  minComboSamples = 3,
): BallTypeSummary<T> {
  const speeds = items.map(b => b.speed).filter((v): v is number => v != null && v > 0);
  const med = speeds.length >= 6 ? median(speeds) : null;

  const bucket = (key: string, label: string, all: T[]): BallBucket<T> => ({
    key,
    label,
    all,
    missed: all.filter(b => b.how !== "back"),
    medianSpeed: median(all.map(b => b.speed).filter((v): v is number => v != null && v > 0)),
  });

  const bySpin: BallBucket<T>[] = ([["top", "Liftadas"], ["back", "Cortadas"]] as const)
    .map(([sp, label]) => bucket(`spin-${sp}`, label, items.filter(b => b.spin === sp)))
    .filter(b => b.all.length > 0);

  const serves = items.filter(b => b.kind === "serve");
  const byServeSpin: BallBucket<T>[] = (
    [["back", "Saques cortados"], ["top", "Saques liftados"]] as const
  )
    .map(([sp, label]) => bucket(`serve-${sp}`, label, serves.filter(b => b.spin === sp)))
    .filter(b => b.all.length >= 3);

  const byPace: BallBucket<T>[] = med === null ? [] : [
    bucket("pace-fast", `Rápidas (≥ ${med} km/h)`, items.filter(b => b.speed != null && b.speed >= med)),
    bucket("pace-slow", `Lentas (< ${med} km/h)`, items.filter(b => b.speed != null && b.speed < med)),
  ].filter(b => b.all.length > 0);

  const groups = new Map<string, { spin: Spin; c: number; r: number; all: T[] }>();
  for (const item of items) {
    if (!item.spin) continue;
    const [c, r] = cellOf([WIDTH - item.land[0], item.land[1]]);
    const key = `${item.spin}-${r}-${c}`;
    const existing = groups.get(key);
    if (existing) existing.all.push(item);
    else groups.set(key, { spin: item.spin, c, r, all: [item] });
  }

  const combos: BallBucket<T>[] = [...groups.entries()]
    .filter(([, g]) => g.all.length >= minComboSamples)
    .map(([key, g]) => {
      const groupMed = median(g.all.map(b => b.speed).filter((v): v is number => v != null && v > 0));
      const base = g.spin === "top" ? "Liftada" : "Cortada";
      const paceWord = med !== null && groupMed !== null ? (groupMed >= med ? " rápida" : " lenta") : "";
      const label = `${base}${paceWord} · ${rows[g.r]} ${columns[g.c]}`;
      return bucket(key, label, g.all);
    })
    .filter(b => b.missed.length > 0)
    .sort((a, b) =>
      b.missed.length / b.all.length - a.missed.length / a.all.length ||
      b.missed.length - a.missed.length,
    )
    .slice(0, 5);

  return { medianSpeed: med, bySpin, byServeSpin, byPace, combos };
}
