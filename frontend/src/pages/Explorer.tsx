import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { SpeciesView, Status, TreeNode } from "../api";
import { ProfileChart } from "../components/charts";
import { Tree } from "../components/Tree";
import { Fetching } from "../components/ui";
import { age, value } from "../format";
import { useGet } from "../hooks";
import { depthOfAge, ocean } from "../ocean/state";

export default function Explorer() {
  const [q, setQ] = useSearchParams();
  const { data, error, retry } = useGet<{ nodes: TreeNode[]; meta: Record<string, string> }>("/api/tree");
  const { data: status } = useGet<Status>("/api/status");
  const [all, setAll] = useState(false);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [compare, setCompare] = useState("");
  const by = useMemo(() => new Map(data?.nodes.map((n) => [n.id, n])), [data]);
  const id = q.get("node");
  const node = id ? by.get(id) : undefined;
  useEffect(() => { if (node) ocean.set({ depth: depthOfAge(node.age) }); }, [node]);
  const { data: sp, error: spe, retry: spr } = useGet<SpeciesView>(node?.species && node.sampled ? `/api/species/${encodeURIComponent(node.species)}` : null);
  if (!data) return <Fetching error={error} retry={retry} what="the evolutionary tree" />;

  const select = (n: string) => setQ({ node: n }, { replace: true });
  const kids = (n: string) => data.nodes.filter((x) => x.parent === n);
  const tips = (n: string): TreeNode[] => { const x = by.get(n)!; return x.species ? [x] : kids(n).flatMap((k) => tips(k.id)); };
  const line = (n: string) => { const out: TreeNode[] = []; let p = by.get(n)?.parent; while (p) { out.push(by.get(p)!); p = by.get(p)!.parent; } return out; };
  const split = (a: string, b: string) => { const s = new Set([a, ...line(a).map((x) => x.id)]); return [by.get(b)!, ...line(b)].find((x) => s.has(x.id))!; };
  const species = data.nodes.filter((n) => n.species).sort((a, b) => a.species!.localeCompare(b.species!));
  const toggle = (n: string) => setCollapsed((c) => { const s = new Set(c); if (!s.delete(n)) s.add(n); return s; });
  const other = compare && node?.species && compare !== node.id ? split(node.id, compare) : null;
  return (
    <div className="page">
      <header className="page-head">
        <h1>Evolutionary explorer</h1>
        <p>Depth is time. Select a species at the surface or an ancestor below it.</p>
        <div className="tools">
          <label className="field"><span>Find a species</span>
            <select value={node?.species ? node.id : ""} onChange={(e) => { const n = by.get(e.target.value)!; if (!n.sampled) setAll(true); setCollapsed(new Set()); select(n.id); }}>
              <option value="" disabled>Choose…</option>{species.map((n) => <option key={n.id} value={n.id}>{n.common_name ? `${n.common_name} (${n.species})` : n.species}</option>)}
            </select></label>
          <label className="check"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} />Show all {species.length} living species</label>
          {collapsed.size > 0 && <button className="text" onClick={() => setCollapsed(new Set())}>Expand every branch</button>}
        </div>
      </header>
      <div className="split">
        <div className="scroll-x column"><Tree nodes={data.nodes} selected={id} onSelect={select} collapsed={collapsed} onlySampled={!all} spacing={all ? 21 : 25} height={500} /></div>
        <aside className="detail" aria-live="polite">
          {!node && <p className="muted">Nothing selected. Solid points are ancestors the recordings can say something about.</p>}
          {node?.species && <>
            <h2>{node.common_name ?? node.species}</h2><p><em>{node.species}</em>, living species</p>
            {node.sampled ? !sp || !status ? <Fetching error={spe} retry={spr} what="its recordings" /> : <>
              <p>{sp.recordings} recordings from {sp.tapes} tapes. Dominant frequency around {value(sp.scalars.dominant_hz.mean, "Hz")}.</p>
              <ProfileChart bands={status.bands} series={[{ label: "Average of its recordings", values: sp.profile, kind: "recorded" }]} />
              <Link className="button" to={`/lab?species=${encodeURIComponent(node.species)}`}>Listen to its recordings</Link>
            </> : <p className="muted">No recordings of this species here. {node.used ? "Published or modern measurements of its calls are used for its ancestors." : "It still shapes the tree but adds no sound."}</p>}
            <label className="field"><span>Distance to another species</span>
              <select value={compare} onChange={(e) => setCompare(e.target.value)}><option value="">Choose…</option>{species.filter((s) => s.id !== node.id).map((s) => <option key={s.id} value={s.id}>{s.common_name ?? s.species}</option>)}</select></label>
            {other && <p>Lineages split {age(other.age)}, so {(other.age * 2).toFixed(1)} million years of separate evolution lie between them. <button className="text" onClick={() => select(other.id)}>Go to that ancestor</button></p>}
          </>}
          {node && !node.species && <>
            <h2>{node.name ?? "Unnamed common ancestor"}</h2>
            <p>Lived about {age(node.age)}. {node.sampled} of its {node.total} living descendants have recordings here.</p>
            {node.reconstruct ? <Link className="button warm" to={`/ancestors?node=${node.id}`}>Reconstruct its acoustics</Link>
              : <p className="muted">{node.blocked}</p>}
            <button className="text" onClick={() => toggle(node.id)}>{collapsed.has(node.id) ? "Expand this branch" : "Collapse this branch"}</button>
            <h3>Next splits towards today</h3>
            <ul className="links">{kids(node.id).map((k) => <li key={k.id}><button className="text" onClick={() => select(k.id)}>{k.name ?? k.common_name ?? k.species ?? `Ancestor of ${k.total} species`}</button><span>{k.species ? "living" : `${k.age.toFixed(1)} Ma`}</span></li>)}</ul>
            <h3>Living descendants</h3>
            <ul className="chips">{tips(node.id).map((t) => <li key={t.id} className={t.sampled ? "" : "off"}><button onClick={() => { if (!t.sampled) setAll(true); select(t.id); }}>{t.common_name ?? t.species}</button></li>)}</ul>
          </>}
          {node && <><h3>Deeper ancestors</h3><ul className="links">{line(node.id).map((a) => <li key={a.id}><button className="text" onClick={() => select(a.id)}>{a.name ?? `Ancestor of ${a.total} species`}</button><span>{a.age.toFixed(1)} Ma</span></li>)}{!line(node.id).length && <li className="muted">None. This is the root of the tree.</li>}</ul></>}
        </aside>
      </div>
      <p className="source">Tree: {data.meta.source}. {data.meta.note}</p>
    </div>
  );
}
