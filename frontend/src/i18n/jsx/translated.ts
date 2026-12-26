import { lang, say } from "../index";

const WORDS = ["aria-label", "title", "placeholder", "alt"];
type Props = Record<string, unknown>;

/** The same props in French. Components such as links only have their inner text read. Never touched: elements marked lang="en", such as the archivists' notes. */
export function translated<P>(type: unknown, given: P): P {
  if (lang.get() === "en") return given;
  const p = given as Props; if (!p || p.lang === "en" || type === "style" || type === "script") return given;
  let out: Props | undefined;
  if (typeof type === "string") for (const k of WORDS) if (typeof p[k] === "string") { const s = say(p[k] as string); if (s !== p[k]) (out ??= { ...p })[k] = s; }
  const c = p.children;
  if (typeof c === "string" || typeof c === "number") { const s = say(String(c)); if (s !== String(c)) (out ??= { ...p }).children = s; }
  else if (Array.isArray(c)) { const t = sentence(c); if (t) (out ??= { ...p }).children = t; }
  return (out ?? given) as P;
}

/** A sentence is often cut in pieces around values and links. Read it whole, translate it, then put the links back. */
function sentence(c: unknown[]): unknown[] | null {
  const text = (x: unknown) => typeof x === "string" || typeof x === "number", none = (x: unknown) => x == null || typeof x === "boolean";
  if (!c.some((x) => typeof x === "string" && /[A-Za-z]/.test(x))) return c.some(text) ? c.map((x) => (text(x) ? say(String(x)) : x)) : null;
  const whole = c.map((x, i) => (text(x) ? String(x) : none(x) ? "" : `\u0001${i}\u0002`)).join(""), s = say(whole, c.length > 1);
  if (s === whole) return c.map((x) => (typeof x === "string" ? say(x) : x));
  return s.split(/\u0001(\d+)\u0002/).map((x, i) => (i % 2 ? c[+x] : x));
}
