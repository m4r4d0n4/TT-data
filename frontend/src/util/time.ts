export function fmtTime(sec: number): string {
  if (!Number.isFinite(sec)) return "--:--";
  const s = Math.max(0, Math.round(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  const mm = String(m).padStart(h ? 2 : 1, "0");
  const ss = String(r).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

/** Parses "h:mm:ss", "m:ss" or plain seconds. Returns NaN when invalid. */
export function parseTime(value: string): number {
  const parts = value.trim().split(":").map((p) => p.trim());
  if (parts.length === 0 || parts.length > 3 || parts.some((p) => p === "" || isNaN(Number(p)))) {
    return NaN;
  }
  return parts.reduce((acc, p) => acc * 60 + Number(p), 0);
}
