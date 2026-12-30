/**
 * The interface is written in Spanish. When the language is English, every text is looked up in
 * ``en`` just before it is drawn (see ``jsx-runtime``), so components do not have to care.
 */
import { en } from "./en";

export type Language = "es" | "en";
const KEY = "tt-data:language";

function chosen(): Language {
  try {
    const kept = localStorage.getItem(KEY);
    if (kept === "es" || kept === "en") return kept;
  } catch { /* private browsing */ }
  return navigator.language.toLowerCase().startsWith("es") ? "es" : "en";
}

export const language: Language = chosen();
document.documentElement.lang = language;

export function setLanguage(next: Language) {
  try { localStorage.setItem(KEY, next); } catch { /* only for this visit */ }
  window.location.reload();
}

const escaped = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** Entries with ``{0}``, as patterns; the longest first, so that the most precise one wins. */
const patterns = Object.entries(en).filter(([es]) => es.includes("{"))
  .sort(([a], [b]) => b.length - a.length)
  .map(([es, text]) => ({
    test: new RegExp(`^${es.split(/\{\d\}/).map(escaped).join("(.+?)")}$`),
    order: [...es.matchAll(/\{(\d)\}/g)].map(m => Number(m[1])),
    text,
  }));
const known = new Map<string, string>();

function look(text: string): string {
  if (text in en) return en[text];
  for (const { test, order, text: result } of patterns) {
    const found = text.match(test);
    if (found) return result.replace(/\{(\d)\}/g, (_, n) => t(found[order.indexOf(Number(n)) + 1] ?? ""));
  }
  return text;
}

/** The text in the language of the user. Spaces around it are kept. */
export function t(text: string): string {
  if (language === "es" || !/\p{L}/u.test(text)) return text;
  let result = known.get(text);
  if (result === undefined) {
    const inner = text.trim(), at = text.indexOf(inner);
    result = text.slice(0, at) + look(inner) + text.slice(at + inner.length);
    if (known.size < 5000) known.set(text, result);
  }
  return result;
}
