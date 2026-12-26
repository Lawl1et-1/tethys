import raw from "./fr.txt?raw";

/**
 * English is written in the pages. French comes from fr.txt, looked up when a page is drawn:
 * the JSX runtime in ./jsx passes every visible text through say(). A text without a French
 * line stays in English, and is listed in window.__untranslated so tests can find it.
 */
export type Lang = "en" | "fr";
const KEY = "ancestral-voice-language", TITLE = "Ancestral Voice";
const saved = (): Lang => { try { return localStorage.getItem(KEY) === "fr" ? "fr" : "en"; } catch { return "en"; } };
let now: Lang = saved();
const listeners = new Set<() => void>();
const mark = () => { if (typeof document !== "undefined") document.documentElement.lang = now; };
mark();
export const lang = {
  get: () => now,
  subscribe: (f: () => void) => { listeners.add(f); return () => { listeners.delete(f); }; },
  set(l: Lang) { if (l === now) return; now = l; mark(); try { localStorage.setItem(KEY, l); } catch { /* private window */ } listeners.forEach((f) => f()); },
};

type Rule = { re: RegExp; to: string };
const plain = new Map<string, string>(), rules: Rule[] = [], done = new Map<string, string>();
const spaces = (s: string) => s.replace(/ ([:;?!»%])/g, "\u00a0$1").replace(/« /g, "«\u00a0").replace(/(\d) (?=(Hz|kHz|Ma|Mo|s|dB)\b)/g, "$1\u00a0");
const NUMBER = "[−+-]?\\d[\\d.,]*";
for (const line of raw.split(/\r?\n/)) {
  const cut = line.indexOf(" = ", line.startsWith("p = ") ? 4 : 0);
  if (!line || line.startsWith("# ") || cut < 0) continue;
  let en = line.slice(0, cut), fr = line.slice(cut + 3);
  if (en.includes("(p") && !en.includes(")")) { const c = line.indexOf(" = ", cut + 3); en = line.slice(0, c); fr = line.slice(c + 3); }
  if (!en.includes("{")) { plain.set(en, spaces(fr)); continue; }
  const body = en.replace(/[.*+?^$()|[\]\\]/g, "\\$&").replace(/\{#\}/g, `(${NUMBER})`).replace(/\{\\\?\}/g, "(.*)").replace(/\{\}/g, "(.+?)");
  rules.push({ re: new RegExp(`^${body}$`, "s"), to: spaces(fr) });
}
// The most specific sentence wins.
rules.sort((a, b) => b.re.source.length - a.re.source.length);

const missing = new Set<string>(), made = new Set<string>(); // made: French already, seen again one level deeper
if (typeof window !== "undefined") (window as unknown as { __untranslated?: Set<string> }).__untranslated = missing;

/** 1,261 becomes 1 261 and 0.35 becomes 0,35, with their units. */
const UNIT = /^([−+-]?\d{1,3}(?:,\d{3})+|[−+-]?\d+(?:\.\d+)?)((?:[ \u00a0]?(?:Hz|kHz|Ma|MB|s|dB|oct|octaves|%|st))?)$/;
function figure(s: string): string | null {
  const m = UNIT.exec(s); if (!m) return null;
  return m[1].replace(/,/g, "\u202f").replace(".", ",") + m[2].replace(/^ /, "\u00a0").replace("MB", "Mo").replace("octaves", "octaves").replace(/^%/, "\u00a0%");
}

function find(s: string): string | null {
  const p = plain.get(s); if (p !== undefined) return p;
  const edge = /^((?:\u0001\d+\u0002)*)(.*?)((?:\u0001\d+\u0002)*)$/s.exec(s)!; // links or values before and after a sentence
  if (edge[2] && edge[2] !== s) { const whole = byRule(s); if (whole !== null) return whole; const mid = find(edge[2]); return mid === null ? null : edge[1] + mid + edge[3]; }
  return byRule(s);
}
function byRule(s: string): string | null {
  const f = figure(s); if (f !== null) return f;
  for (const r of rules) {
    const m = r.re.exec(s); if (!m) continue;
    if (r.to === "$1, $2") { const all = s.split(/, (?![^(]*\))/), parts = all.map(find); if (parts.every((x) => x === null)) continue; return parts.map((x, i) => x ?? all[i]).join(", "); }
    return r.to.replace(/\$(\d)/g, (_, i) => say(m[+i] ?? ""));
  }
  if (/^[A-Z]/.test(s)) return null;
  const up = plain.get(s[0]?.toUpperCase() + s.slice(1)); // "whistles" in the middle of a sentence
  return up === undefined ? null : up[0].toLowerCase() + up.slice(1);
}

/** Translate one text. Spaces around it are kept. A quiet look is not listed when it finds nothing. */
export function say(text: string, quiet = false): string {
  if (now === "en" || !/[A-Za-z\d]/.test(text) || made.has(text)) return text;
  const was = done.get(text); if (was !== undefined) return was;
  const [, a, s, z] = /^(\s*)(.*?)(\s*)$/s.exec(text)!, got = find(s);
  if (got === null && !quiet && /[A-Za-z]{2}/.test(s) && !made.has(s)) missing.add(s);
  if (got !== null) made.add(got);
  const out = a + (got ?? s) + z; if (done.size > 20000) done.clear(); if (got !== null || !quiet) done.set(text, out);
  return out;
}
export const locale = () => (now === "fr" ? "fr" : "en-GB");
export const pageTitle = (name?: string) => (name ? `${say(name)} | ${TITLE}` : TITLE);
