import { useEffect, useRef, useState } from "react";
import type { Feature } from "../api";
import { hz, short, value } from "../format";

type Series = { label: string; values: (number | null)[]; kind: "recorded" | "hypothetical" | "muted"; low?: (number | null)[]; high?: (number | null)[] };

/** Average loudness across frequency. Gaps are bands nobody could record. */
const TOP = 5, FLOOR = -60;
/** Level in dB to a 0..1 depth, from +5 dB at the top to -60 dB at the bottom. */
export const depth = (db: number) => (TOP - Math.min(TOP, Math.max(FLOOR, db))) / (TOP - FLOOR);

export function ProfileChart({ bands, series }: { bands: number[]; series: Series[] }) {
  const box = useRef<HTMLElement>(null), [W, setW] = useState(720);
  // One unit is one pixel, so the labels keep their size on a phone.
  useEffect(() => {
    if (!box.current || typeof ResizeObserver === "undefined") return;
    const o = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width)))); o.observe(box.current); return () => o.disconnect();
  }, []);
  const H = 220, L = 46, B = 26;
  const lx = (f: number) => L + ((Math.log(f) - Math.log(bands[0])) / (Math.log(bands[bands.length - 1]) - Math.log(bands[0]))) * (W - L - 8);
  const y = (d: number) => 10 + depth(d) * (H - B - 10);
  const line = (v: (number | null)[]) => {
    let pen = false;
    return v.map((d, i) => { if (d == null) { pen = false; return ""; } const c = `${pen ? "L" : "M"}${lx(bands[i]).toFixed(1)},${y(d).toFixed(1)}`; pen = true; return c; }).join("");
  };
  const area = (s: Series) => {
    const ok = bands.map((_, i) => i).filter((i) => s.low?.[i] != null && s.high?.[i] != null);
    if (ok.length < 2) return "";
    return `M${ok.map((i) => `${lx(bands[i])},${y(s.high![i]!)}`).join("L")}L${ok.reverse().map((i) => `${lx(bands[i])},${y(s.low![i]!)}`).join("L")}Z`;
  };
  return (
    <figure className="chart" ref={box}>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Spectral profile: ${series.map((s) => s.label).join(", ")}`}>
        {[0, -20, -40, -60].map((d) => <g key={d}><line x1={L} x2={W - 8} y1={y(d)} y2={y(d)} className="grid" /><text x={L - 8} y={y(d)} dy="0.32em" textAnchor="end">{d}</text></g>)}
        <text x={L - 8} y={y(-60) + 17} textAnchor="end">dB</text>
        {[50, 200, 1000, 5000, 20000].map((f) => <text key={f} x={lx(f)} y={H - 6} textAnchor={f === 20000 ? "end" : "middle"}>{hz(f)}</text>)}
        {series.map((s) => s.low && <path key={`a${s.label}`} d={area(s)} className={`band ${s.kind}`} />)}
        {series.map((s) => <path key={s.label} d={line(s.values)} className={`line ${s.kind}`} />)}
      </svg>
      <figcaption>{series.map((s) => <span key={s.label} className={`key ${s.kind}`}>{s.label}</span>)}</figcaption>
    </figure>
  );
}

const WORDS = { constrained: "narrowed by the tree", weak: "barely narrowed", unconstrained: "not narrowed" } as const;

/** Living descendants as points, the ancestor as an interval on one axis. */
export function FeatureIntervals({ features, meta }: { features: Record<string, Feature>; meta: Record<string, { label: string; unit: string }> }) {
  return (
    <div className="intervals" role="table" aria-label="Reconstructed features with 80% intervals">
      {Object.entries(features).map(([k, f]) => {
        const log = meta[k].unit === "Hz" || meta[k].unit === "s";
        const t = (v: number) => (log ? Math.log2(Math.max(v, 1e-3)) : v);
        const vs = [f.value, f.low, f.high, ...f.living.map((l) => l.value)].filter((v): v is number => v != null).map(t);
        const lo = Math.min(...vs), hi = Math.max(...vs), pad = (hi - lo) * 0.04 || 1;
        const x = (v: number) => ((t(v) - lo + pad) / (hi - lo + 2 * pad)) * 100;
        return (
          <div className="interval" role="row" key={k}>
            <span role="rowheader">{meta[k].label}</span>
            <span role="cell" className="num">{value(f.value, meta[k].unit)}</span>
            <span role="cell" className="track">
              {f.low != null && f.high != null && <i className="range" style={{ left: `${x(f.low)}%`, width: `${x(f.high) - x(f.low)}%` }} />}
              {f.living.map((l) => l.value != null && <i key={l.species} className="living" title={`${l.species}: ${value(l.value, meta[k].unit)}`} style={{ left: `${x(l.value)}%` }} />)}
              {f.value != null && <i className="estimate" style={{ left: `${x(f.value)}%` }} />}
            </span>
            <span role="cell" className="muted small">{f.low != null ? `${value(f.low, meta[k].unit)} to ${value(f.high, meta[k].unit)}` : "no interval"}</span>
            <span role="cell" className={`conf ${f.confidence ?? "none"}`}>{f.confidence ? WORDS[f.confidence] : "unknown"}</span>
          </div>
        );
      })}
    </div>
  );
}

export function Weights({ weights }: { weights: { species: string; weight: number; descendant: boolean }[] }) {
  const top = weights.slice(0, 10), max = Math.max(...top.map((w) => Math.abs(w.weight)), 1e-6);
  return (
    <ul className="weights">
      {top.map((w) => (
        <li key={w.species}><em>{short(w.species)}</em><i style={{ width: `${(Math.abs(w.weight) / max) * 100}%` }} className={w.descendant ? "in" : "out"} /><span>{(w.weight * 100).toFixed(0)}%</span></li>
      ))}
    </ul>
  );
}
