import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import type { Call, Method, Reconstruction, Status, TreeNode } from "../api";
import { FeatureIntervals, ProfileChart, Weights } from "../components/charts";
import { NodePicker, reconstructable } from "../components/NodePicker";
import { CALLS, Fetching, JobProgress, Section, Select, methodOptions } from "../components/ui";
import { age, short, value } from "../format";
import { useGet, useJob } from "../hooks";

export default function Ancestors() {
  const [q, setQ] = useSearchParams();
  const { data: tree, error, retry } = useGet<{ nodes: TreeNode[] }>("/api/tree");
  const { data: status } = useGet<Status>("/api/status");
  const [method, setMethod] = useState<Method>("pagel");
  const [call, setCall] = useState<Call>("all");
  const [model, setModel] = useState("");
  const [previous, setPrevious] = useState<Reconstruction | null>(null);
  const { job, result: r, error: je, busy, start, reset } = useJob<Reconstruction>("/api/reconstruct");
  const ok = tree ? reconstructable(tree.nodes) : [];
  const node = ok.find((n) => n.id === q.get("node"))?.id ?? ok.find((n) => n.name?.startsWith("Delphinidae"))?.id ?? ok[0]?.id;
  useEffect(() => { reset(); setPrevious(null); }, [node, reset]);
  if (!tree || !status) return <Fetching error={error} retry={retry} what="the ancestral lab" />;
  if (!node) return <p className="state">No ancestor can be reconstructed yet. More species need recordings.</p>;
  const m = model || status.models[0]?.key;
  const go = () => { if (r) setPrevious(r); start({ node, method, call, model: m }); };
  const stale = r && (r.method !== method || r.call !== call || r.model !== m);
  const other = previous && r && previous.method !== r.method ? previous : null;
  return (
    <div className="page">
      <header className="page-head"><h1>Ancestral voice lab</h1><p>Estimate how an extinct ancestor may have sounded, from the living species around it on the tree.</p></header>
      <div className="setup">
        <NodePicker nodes={tree.nodes} value={node} onChange={(id) => setQ({ node: id }, { replace: true })} />
        <div className="setup-form">
          <Select label="Method" value={method} onChange={setMethod} options={methodOptions(status)} />
          <Select label="Evidence" value={call} onChange={setCall} options={CALLS} />
          {status.models.length > 0 && <Select label="Embedding model" value={m} onChange={setModel} options={status.models.map((x) => [x.key, x.label])} />}
          <button className="button warm" disabled={busy || !m} onClick={go}>{busy ? "Reconstructing…" : "Reconstruct"}</button>
          {stale && !busy && <p className="muted small">Settings changed. Run again to update the result below.</p>}
          <JobProgress job={job} error={je} />
        </div>
      </div>
      {!r && !busy && !je && <p className="state muted">Nothing computed yet for this ancestor. Press Reconstruct to run it.</p>}
      {r && <div className={busy ? "results dim" : "results"}>
        <Section title={r.name ?? `Ancestor of ${r.descendants.length} species`}>
          <p className="wide">Lived about {age(r.age)}. Method: {r.method_label}, using {r.weights.length} living species, {r.evidence_species.length} of them its descendants.</p>
          {r.warnings.map((w) => <p className="warn" key={w}>{w}</p>)}
        </Section>
        <Section title="Estimated acoustic features">
          <p className="legend"><span className="key recorded">Living descendants, measured</span><span className="key hypothetical">Ancestor, estimated with 80% interval</span></p>
          <FeatureIntervals features={r.features} meta={status.features} />
          <p className="muted small">“Not narrowed” means the estimate is no more precise than knowing the animal was a {r.peer_group}. Take those rows as unknown.</p>
        </Section>
        <Section title="Estimated spectral profile">
          <ProfileChart bands={status.bands} series={[{ label: "Ancestor, 80% interval", values: r.profile.mean, low: r.profile.low, high: r.profile.high, kind: "hypothetical" }, ...(other ? [{ label: `Previous run: ${other.method_label}`, values: other.profile.mean, kind: "muted" as const }] : [])]} />
        </Section>
        <div className="two">
          <Section title="Where the estimate comes from"><Weights weights={r.weights} /><p className="muted small">Weight of each living species, averaged over features. Turquoise species descend from this ancestor.</p></Section>
          <Section title="Estimated embedding">
            {r.embedding.nearest.length > 0 && r.embedding.strength > 0.02 ? <><ol className="ranked">{r.embedding.nearest.map((n) => <li key={n.species}><em>{short(n.species)}</em><span className="num">{n.similarity.toFixed(2)}</span></li>)}</ol>
              <p className="muted small">Living species closest to the ancestor's {r.embedding.dimensions}-dimensional position. It lies {(r.embedding.strength * 100).toFixed(0)}% as far from the average as a typical living species.</p></>
              : <p>The estimate sits at the average of all species, so it carries no distinct character.</p>}
          </Section>
        </div>
        {other && <Section title="Compared with your previous run"><div className="scroll-x"><table><thead><tr><th>Feature</th><th>{r.method_label}</th><th>{other.method_label}</th></tr></thead><tbody>{Object.keys(r.features).map((k) => <tr key={k}><th>{status.features[k].label}</th><td className="num">{value(r.features[k].value, status.features[k].unit)}</td><td className="num">{value(other.features[k].value, status.features[k].unit)}</td></tr>)}</tbody></table></div></Section>}
        <p><Link className="button warm" to={`/listen?node=${r.node}`}>Turn this estimate into sound</Link></p>
      </div>}
    </div>
  );
}
