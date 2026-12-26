import { useMemo, useState, type KeyboardEvent } from "react";
import type { TreeNode } from "../api";
import { age, short } from "../format";

/** Phylogeny drawn as a water column: today is the surface, time is depth. */
interface Props {
  nodes: TreeNode[]; selected?: string | null; onSelect?: (id: string) => void;
  collapsed?: Set<string>; height?: number; spacing?: number; labels?: boolean; onlySampled?: boolean; commonNames?: boolean;
}
interface Placed extends TreeNode { x: number; y: number; kids: Placed[]; folded: boolean }

export function layout(nodes: TreeNode[], opts: { collapsed: Set<string>; onlySampled: boolean; spacing: number; depth: number }) {
  const kids = new Map<string | null, TreeNode[]>();
  nodes.forEach((n) => kids.set(n.parent, [...(kids.get(n.parent) ?? []), n]));
  const root = kids.get(null)![0];
  let column = 0;
  const all: Placed[] = [];
  // An ancestor with an estimate always has its point, even when only published values stand behind it.
  const known = new Map<string, boolean>();
  const holds = (n: TreeNode): boolean => { let v = known.get(n.id); if (v == null) known.set(n.id, (v = n.reconstruct || (kids.get(n.id) ?? []).some(holds))); return v; };
  const place = (n: TreeNode, under = false): Placed | null => {
    if (opts.onlySampled && n.sampled === 0 && !under && !holds(n)) return null;
    const inside = n.reconstruct && n.sampled === 0;
    const folded = opts.collapsed.has(n.id);
    const below = folded ? [] : (kids.get(n.id) ?? []).slice().sort((a, b) => a.total - b.total).map((k) => place(k, inside || under)).filter((k): k is Placed => !!k);
    // With unsampled species hidden, a split with one visible side is not a split.
    if (below.length === 1 && !n.species && !n.reconstruct) return below[0];
    const x = below.length ? (below[0].x + below[below.length - 1].x) / 2 : column++ * opts.spacing;
    const p: Placed = { ...n, x, y: (n.species ? 0 : n.age / root.age) * opts.depth, kids: below, folded };
    all.push(p);
    return p;
  };
  const top = place(root);
  return { root: top, all, width: Math.max(0, column - 1) * opts.spacing, maxAge: root.age };
}

const NONE = new Set<string>();

export function Tree({ nodes, selected, onSelect, collapsed = NONE, height = 460, spacing = 30, labels = true, onlySampled = false, commonNames = true }: Props) {
  const [hover, setHover] = useState<string | null>(null);
  const top = labels ? 150 : 14, side = labels ? 44 : 16, right = labels ? 110 : 16;
  const t = useMemo(() => layout(nodes, { collapsed, onlySampled, spacing, depth: height }), [nodes, collapsed, onlySampled, spacing, height]);
  // Click areas stop halfway to the nearest point, so none covers its neighbour.
  const reach = useMemo(() => new Map(t.all.map((a) => [a.id, Math.max(4, Math.min(12, ...t.all.filter((b) => b.id !== a.id).map((b) => Math.hypot(a.x - b.x, a.y - b.y) / 2)))])), [t]);
  const parents = useMemo(() => new Map(nodes.map((n) => [n.id, n.parent])), [nodes]);
  const lit = useMemo(() => {
    const focus = hover ?? selected;
    if (!focus) return null;
    const s = new Set<string>();
    for (const n of t.all) {
      let p: string | null | undefined = n.id;
      while (p) { if (p === focus) { s.add(n.id); break; } p = parents.get(p); }
    }
    return s;
  }, [hover, selected, t, parents]);
  const ticks = [0, 5, 10, 15, 20, 25, 30, 35].filter((a) => a <= t.maxAge);
  const w = t.width + side + right, h = height + top + 26;
  const act = (id: string) => (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect?.(id); }
  };
  const focused = hover ? t.all.find((n) => n.id === hover) : null;
  return (
    <svg className="tree" width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="group" aria-label="Evolutionary tree of whales and dolphins; depth is time">
      <g transform={`translate(${side},${top})`}>
        {labels && ticks.map((a) => (
          <g key={a} transform={`translate(0,${(a / t.maxAge) * height})`}>
            <line x1={-16} x2={t.width + 12} className={a ? "tick" : "surface"} />
            <text x={t.width + 20} dy="0.32em" className="ticklabel">{a ? `${a} Ma` : "today"}</text>
          </g>
        ))}
        {t.all.flatMap((p) => p.kids.map((k) => {
          const r = Math.min(9, Math.abs(k.x - p.x), Math.max(0, p.y - k.y)), s = Math.sign(k.x - p.x);
          return <path key={k.id} className={`branch${k.sampled ? "" : " unsampled"}${lit?.has(k.id) && lit.has(p.id) ? " lit" : ""}`}
            d={`M${p.x},${p.y}H${k.x - s * r}Q${k.x},${p.y} ${k.x},${p.y - r}V${k.y}`} />;
        }))}
        {t.all.map((n) => {
          const tip = !!n.species;
          const title = tip ? `${n.common_name ?? n.species}, ${n.sampled ? "has recordings" : "no recordings here"}`
            : `${n.name ?? "Unnamed common ancestor"}, ${age(n.age)}, ${n.sampled} of ${n.total} descendants recorded`;
          return (
            <g key={n.id} transform={`translate(${n.x},${n.y})`} tabIndex={onSelect ? 0 : undefined} role={onSelect ? "button" : undefined} aria-label={title}
              aria-pressed={onSelect ? selected === n.id : undefined}
              data-node={n.id} className={`node ${tip ? "tip" : "ancestor"}${n.sampled ? "" : " unsampled"}${n.reconstruct ? " can" : ""}${selected === n.id ? " selected" : ""}`}
              onClick={() => onSelect?.(n.id)} onKeyDown={act(n.id)} onPointerEnter={() => setHover(n.id)} onPointerLeave={() => setHover(null)}>
              <circle r={reach.get(n.id)} className="hit" />
              {n.folded ? <path d="M0,0L-8,-14H8Z" className="fold" /> : <circle r={tip ? 3 : 4.2} className="dot" />}
              {labels && tip && <text transform="rotate(-52)" x={10} dy="0.3em">{commonNames && n.common_name ? n.common_name : short(n.species!)}</text>}
              {labels && n.folded && <text transform="rotate(-52)" x={18} dy="0.3em">{n.name ?? `${n.total} species`}</text>}
            </g>
          );
        })}
        {focused && !focused.species && (
          <g className="callout" transform={`translate(${Math.min(focused.x + 14, Math.max(0, t.width - 190))},${focused.y + 20})`} pointerEvents="none">
            <text>{focused.name ?? "Unnamed ancestor"}</text>
            <text dy="1.25em" className="sub">{focused.age.toFixed(1)} Ma, {focused.sampled} of {focused.total} descendants recorded</text>
          </g>
        )}
      </g>
    </svg>
  );
}
