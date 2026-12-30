import { language } from "../i18n";

/** Splits a video title such as "2026-11-21 Jornada 8 - Club Norte · tramo 1" into name and date. */
export function splitTitle(title: string): { name: string; date: string } {
  const found = title.match(/^(\d{4})-(\d\d)-(\d\d)[\s\-–·]*(.+)$/);
  const day = found && new Date(Number(found[1]), Number(found[2]) - 1, Number(found[3]));
  return {
    name: found ? found[4] : title,
    date: day ? day.toLocaleDateString(language, { day: "numeric", month: "short", year: "numeric" }) : "",
  };
}

/** ISO date prefix (YYYY-MM-DD) when the match title starts with a date, else empty string. */
export function titleDateKey(title: string): string {
  const found = title.match(/^(\d{4}-\d\d-\d\d)\b/);
  return found ? found[1] : "";
}
