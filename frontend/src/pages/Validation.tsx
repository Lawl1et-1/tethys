import { useState } from "react";
import type { Call, Experiments, LooRow, Status, Validation as Result } from "../api";
import { ProfileChart } from "../components/charts";
import V3Results from "../components/V3Results";
import { CALLS, Fetching, JobProgress, Section, Select } from "../components/ui";
import { short, value } from "../format";
import { useGet, useJob } from "../hooks";

export const LABELS: Record<string, string> = {
  pagel: "Brownian motion, Pagel's lambda", brownian: "Brownian motion", ou: "Ornstein-Uhlenbeck", weighted: "Distance-weighted average",
  nearest: "Copy the nearest relative", global: "Average of all species", equipment: "Similar equipment (control)",
};
const TREE = ["pagel", "brownian", "ou", "weighted"];

/** Plain-language verdict, derived from the stored numbers and nothing else.
 *  A difference is only claimed when its paired 95% interval excludes zero. */
export function verdict(m: Record<string, LooRow>): string[] {
  const best = TREE.filter((k) => m[k]).sort((a, b) => m[a].mae - m[b].mae)[0];
  const b = m[best], name = LABELS[best];
  const against = (rival: "global" | "nearest" | "equipment", what: string) => {
    const [lo, hi] = b[`vs_${rival}_ci`], pct = Math.abs((1 - b.mae / m[rival].mae) * 100).toFixed(0);
    return hi < 0 ? `beats ${what}, with ${pct}% less error` : lo > 0 ? `loses to ${what}, with ${pct}% more error` : `cannot be told apart from ${what}`;
  };
  return [
    `The best tree method (${name}) ${against("global", "ignoring evolution and averaging all species")}.`,
    `It ${against("nearest", "copying the nearest living relative")}.`,
    m.equipment.mae <= b.mae || b.vs_equipment_ci[1] >= 0
      ? `It ${against("equipment", "grouping species by recording equipment")}. Part of any success here may reflect how animals were recorded and not how they evolved.`
      : `It ${against("equipment", "grouping species by recording equipment")}, so equipment alone does not explain the result.`,
  ];
}

function MethodChart({ methods, ceiling }: { methods: Record<string, LooRow>; ceiling?: number }) {
  const rows = Object.entries(methods).sort((a, b) => a[1].mae - b[1].mae);
  const max = Math.max(...rows.map(([, r]) => r.mae_ci[1])) * 1.05;
  return (
    <div className="methods" role="table" aria-label="Prediction error by method, lower is better">
      {rows.map(([k, r]) => (
        <div role="row" key={k} className={TREE.includes(k) ? "tree-method" : ""}>
          <span role="rowheader">{LABELS[k] ?? k}</span>
          <span role="cell" className="track">{ceiling && <i className="ceiling" style={{ left: `${(ceiling / max) * 100}%` }} />}
            <i className="range" style={{ left: `${(r.mae_ci[0] / max) * 100}%`, width: `${((r.mae_ci[1] - r.mae_ci[0]) / max) * 100}%` }} /><i className="estimate" style={{ left: `${(r.mae / max) * 100}%` }} /></span>
          <span role="cell" className="num">{r.mae.toFixed(2)}</span>
        </div>
      ))}
    </div>
  );
}

function Stored({ status, data, error, retry }: { status: Status; data: Experiments | null; error: string | null; retry: () => void }) {
  const [scope, setScope] = useState("toothed/all");
  const [model, setModel] = useState("");
  if (!data) return <Fetching error={error} retry={retry} what="experiment results" />;
  const have = Object.keys(data.loo);
  if (!have.length) return <p className="state">No stored experiments. Run scripts/run_validation.py loo.</p>;
  const m = [model, status.models[0]?.key].find((k) => k && have.includes(k)) ?? have[0], loo = data.loo[m], s = loo[scope] ?? Object.values(loo)[0];
  const perm = data.permutation[m]?.[scope.split("/")[0]], ceiling = data.ceiling[m], clade = data.clade[m];
  const p = (v: number, n: number) => (v <= 1.01 / (n + 1) ? `p < ${(1 / n).toFixed(3)}` : `p = ${v.toFixed(3)}`);
  return (
    <>
      <div className="tools">
        <Select label="Species hidden" value={scope} onChange={setScope} options={[["toothed/all", "Toothed whales only"], ["toothed/tonal", "Toothed whales, tonal calls"], ["toothed/matched", "Toothed whales, shared band below 9 kHz"], ["all/all", "All whales and dolphins"]]} />
        <Select label="Embedding model" value={m} onChange={setModel} options={have.map((k) => [k, status.models.find((x) => x.key === k)?.label ?? k])} />
      </div>
      <ul className="verdict">{verdict(s.methods).map((v) => <li key={v}>{v}</li>)}</ul>
      <MethodChart methods={s.methods} ceiling={ceiling?.mae} />
      <p className="muted small">Average error over {s.species} hidden species and 11 features, in units of the normal spread between species. Lower is better; bars are 95% intervals. {ceiling && `The dashed line (${ceiling.mae.toFixed(2)}) is the error of predicting a species from half of its own tapes, a practical limit.`}</p>
      <div className="scroll-x"><table><thead><tr><th>Method</th><th>Feature error</th><th>Profile error</th><th>Embedding similarity</th><th>Average rank</th><th>80% interval holds</th><th>Error, whole group hidden</th></tr></thead>
        <tbody>{Object.entries(s.methods).sort((a, b) => a[1].mae - b[1].mae).map(([k, r]) => <tr key={k}><th>{LABELS[k]}</th><td className="num">{r.mae.toFixed(2)}</td><td className="num">{r.profile_rmse_db.toFixed(1)} dB</td><td className="num">{r.cosine?.toFixed(2) ?? "undefined"}</td><td className="num">{r.rank?.toFixed(1) ?? "undefined"}</td><td className="num">{r.cover_80 != null ? `${(r.cover_80 * 100).toFixed(0)}%` : "no interval"}</td><td className="num">{clade?.[k]?.mae.toFixed(2) ?? "not run"}</td></tr>)}</tbody></table></div>
      {perm && <p className="wide">Shuffling the species on the tree {perm.n_permutations} times: the real tree gives a feature error of {perm.mae.toFixed(2)} against {perm.mae_null_mean.toFixed(2)} for shuffled trees ({p(perm.mae_p, perm.n_permutations)}), and an embedding similarity of {perm.cosine.toFixed(2)} against {perm.cosine_null_mean.toFixed(2)} ({p(perm.cosine_p, perm.n_permutations)}).</p>}
    </>
  );
}

function Live({ status }: { status: Status }) {
  const [species, setSpecies] = useState("Orcinus orca");
  const [call, setCall] = useState<Call>("all");
  const [method, setMethod] = useState("pagel");
  const { job, result: r, error, busy, start, reset } = useJob<Result>("/api/validate");
  const change = (f: () => void) => { f(); reset(); };
  const m = r?.methods[method];
  return (
    <>
      <div className="tools">
        <Select label="Species to hide" value={species} onChange={(v) => change(() => setSpecies(v))} options={status.per_species.map((s) => [s.species, s.common_name] as [string, string]).sort((a, b) => a[1].localeCompare(b[1]))} />
        <Select label="Sounds" value={call} onChange={(v) => change(() => setCall(v))} options={CALLS} />
        <button className="button" disabled={busy || !status.models.length} onClick={() => start({ species, call, model: status.models[0].key })}>{busy ? "Testing…" : "Hide it and predict"}</button>
      </div>
      <JobProgress job={job} error={error} />
      {r && m && <div className="results">
        <p className="wide">Predicted from {r.evidence_species} other species. Closest relatives available: {r.nearest.map((n) => `${short(n.species)} (split ${n.split_age.toFixed(1)} Ma)`).join(", ")}.</p>
        <div className="scroll-x"><table className="pick"><thead><tr><th>Method</th><th>Feature error</th><th>Profile error</th><th>Embedding similarity</th><th>Rank of the true species</th></tr></thead>
          <tbody>{Object.entries(r.methods).sort((a, b) => a[1].score.mae - b[1].score.mae).map(([k, v]) => <tr key={k} className={k === method ? "on" : ""}><th><button className="text" aria-pressed={k === method} onClick={() => setMethod(k)}>{v.label}</button></th><td className="num">{v.score.mae.toFixed(2)}</td><td className="num">{v.score.profile_rmse_db.toFixed(1)} dB</td><td className="num">{v.score.cosine?.toFixed(2) ?? "undefined"}</td><td className="num">{v.score.rank ? `${v.score.rank} of ${v.score.n_candidates}` : "undefined"}</td></tr>)}</tbody></table></div>
        <h3>{r.common_name}: predicted by “{m.label}” against reality</h3>
        <ProfileChart bands={status.bands} series={[{ label: "Predicted without its recordings", values: m.profile, kind: "hypothetical" }, { label: "Actual recordings", values: r.actual_profile, kind: "recorded" }]} />
        <div className="scroll-x"><table><thead><tr><th>Feature</th><th>Predicted</th><th>80% interval</th><th>Actual</th></tr></thead><tbody>{Object.entries(m.features).map(([k, f]) => {
          const u = status.features[k].unit, hit = f.low == null || f.actual == null ? null : f.actual >= f.low && f.actual <= f.high!;
          return <tr key={k}><th>{status.features[k].label}</th><td className="num">{value(f.predicted, u)}</td><td className="num muted">{f.low == null ? "none" : `${value(f.low, u)} to ${value(f.high, u)}`}</td><td className="num">{value(f.actual, u)}{hit === false && <span className="off"> outside</span>}</td></tr>;
        })}</tbody></table></div>
      </div>}
    </>
  );
}

export default function Validation() {
  const { data: status, error, retry } = useGet<Status>("/api/status");
  const { data: v3, error: ve, retry: vr } = useGet<Experiments>("/api/experiments");
  if (!status) return <Fetching error={error} retry={retry} what="validation" />;
  return (
    <div className="page">
      <header className="page-head"><h1>Validation lab</h1><p>We cannot check an extinct voice. We can hide a living one, predict it from its relatives, and compare.</p></header>
      {v3?.v3 && <V3Results v={v3.v3} />}
      {v3?.v3?.final && <p className="wide muted">Below is the first version of this work: other sound measurements, all whales together, one large archive. It is kept so the two can be compared.</p>}
      <Section title={v3?.v3?.final ? "First version: results over every species" : "Results over every species"}><Stored status={status} data={v3} error={ve} retry={vr} /></Section>
      <Section title={v3?.v3?.final ? "First version: run the test yourself" : "Run the test yourself"}><Live status={status} /></Section>
    </div>
  );
}
