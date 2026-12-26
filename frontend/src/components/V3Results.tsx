import type { Paired, V3 } from "../api";
import { Section } from "./ui";

const NAMES: Record<string, string> = {
  old: "Old method", b: "Old method plus tape noise", b_trees: "Tape noise and 150 trees", b_trees_size: "Tape noise, 150 trees, body length", full: "Hierarchical Bayesian model",
  average: "Average of three tree models", mean: "Group mean, no tree", equipment: "Recorder only, no biology", tree_equipment: "Tree and recorder together",
};
const f2 = (v: number) => v.toFixed(2), signed = (v: number) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(2)}`;
const range = (p: Paired) => `${signed(p.t95[0])} to ${signed(p.t95[1])}`;
const pc = (v: number) => `${Math.round(v * 100)}%`;

/** Error bars drawn as marks on one shared scale, best first. */
function Ladder({ rows, ceiling }: { rows: [string, number][]; ceiling?: number }) {
  const top = Math.max(...rows.map((r) => r[1])) * 1.08;
  return (
    <div className="ladder" role="table" aria-label="Average error by method">
      {[...rows].sort((a, b) => a[1] - b[1]).map(([k, v]) => (
        <div role="row" key={k}><span role="rowheader">{NAMES[k] ?? k}</span><span className="bar" role="cell"><i style={{ width: `${(v / top) * 100}%` }} className={k === "old" ? "old" : ""} />{ceiling != null && <b style={{ left: `${(ceiling / top) * 100}%` }} />}</span><span role="cell" className="num">{f2(v)}</span></div>
      ))}
    </div>
  );
}

export default function V3Results({ v }: { v: V3 }) {
  const { final: t, selection: s, generator: g, setup } = v;
  if (!t) return null;
  const same = t.winner === "old", won = t.used_in_app !== "old", d = t.winner_minus_old, e = t.mae;
  const unseen = Object.entries(e).filter(([k]) => ["b", "b_trees", "b_trees_size", "average", "full"].includes(k) && k !== t.winner).sort((a, b) => a[1] - b[1])[0];
  const order = ["mean", "equipment", "old", ...(same ? [] : [t.winner]), "tree_equipment"].filter((k) => e[k] != null);
  return (
    <>
      <Section title="The final test">
        <p className="lead">{same ? "No new model beat the old method on the working data, so the goal of 10% less error was missed. The old method stays in use, on better data. On recordings it had never met, it still did clearly better than a plain average of the group." : won ? `The new model beat the old method on tapes that nobody had used before. It is the one in use.` : `The new model did not beat the old method clearly enough. The old method stays in use, on better data.`}</p>
        <p className="wide">{t.species.length} species of toothed whales were hidden one at a time and predicted from the others. The answers came from tapes locked away before any model was fitted. The test ran once and nothing was adjusted afterwards.</p>
        <Ladder rows={order.map((k) => [k, e[k]])} ceiling={t.ceiling} />
        <p className="muted small">Average error in units of the normal spread between species. Lower is better. The upright mark ({f2(t.ceiling)}) is the error that would remain with a perfect model, because each species has only a few test tapes.</p>
        <div className="scroll-x"><table><thead><tr><th>Comparison</th><th>Difference in error</th><th>95% interval</th><th>Number of species</th></tr></thead><tbody>
          {([...(same ? [] : [[`${NAMES[t.winner]} against the old method`, d], [`${NAMES[t.winner]} against the group mean`, t.winner_minus_mean]]), ["Old method against the group mean", t.old_minus_mean], ["Tree against recorder only", t.tree_minus_equipment], ["Tree and recorder against recorder only", t.both_minus_equipment]] as [string, Paired][]).map(([l, p]) => <tr key={l}><th>{l}</th><td className="num">{signed(p.diff)}</td><td className="num">{range(p)}</td><td className="num">{p.n}</td></tr>)}
        </tbody></table></div>
        <p className="muted small">A negative difference favours the first method. An interval that contains zero means the test cannot tell them apart. The rows with a recorder use the tree model with tape noise and 150 trees.</p>
        <ul className="verdict">
          {!same && <li>The goal was at least 10% less error, with the whole interval below zero. The error changed by {t.gain_percent > 0 ? "−" : "+"}{Math.abs(t.gain_percent).toFixed(1)}%. {t.goal_met ? "The goal was met." : "The goal was missed."}</li>}
          <li>Whistles are predicted well, pulsed calls are not: error {f2(t.by_kind.whistle.old)} against {f2(t.by_kind.whistle.mean)} for the group mean, and {f2(t.by_kind.pulsed.old)} against {f2(t.by_kind.pulsed.mean)} for pulsed calls. For pulsed calls the tree cannot be told apart from the average, so treat those ancestors as rough guesses.</li>
          {unseen && unseen[1] < e.old && <li>{Object.values(v.unselected ?? {}).filter((p) => p.diff < 0).length || "Some"} of the five models that had not been selected had a lower error here. The lowest was {f2(unseen[1])}: {NAMES[unseen[0]].toLowerCase()}. None is used, because choosing now would mean picking a winner after seeing the answers. None of the gaps is clear either.{v.unselected?.[unseen[0]] && ` The largest difference from the old method is ${signed(v.unselected[unseen[0]].diff)}, with a 95% interval of ${range(v.unselected[unseen[0]])}.`} A fair test would need new recordings.</li>}
          <li>Of the improvement that was possible over the group mean, {Object.entries(t.share_of_reachable_gain).map(([k, q]) => `the ${NAMES[k].toLowerCase()} reached ${pc(q)}`).join(" and ")}.</li>
          <li>Shuffling species within their groups {t.permutation.n.toLocaleString("en-GB")} times gives an error of {f2(t.permutation.shuffled_mean)}, against {f2(t.permutation.real)} for the real tree (p = {t.permutation.p.toFixed(3)}). {t.permutation.p < 0.05 ? "Close relatives do carry extra information." : "So there is no sign that the fine branches of the tree help beyond the broad groups."}</li>
          <li>The 80% intervals held the true value {Object.entries(t.coverage).map(([k, c]) => `${pc(c["80"].covered)} of the time for the ${NAMES[k].toLowerCase()}`).join(" and ")}.</li>
        </ul>
      </Section>
      {s && <Section title="Better data or a better model?">
        <p className="wide">The same comparison on the {s.species} species of the working data, where the model was chosen. Each column adds a source of information.</p>
        <div className="scroll-x"><table><thead><tr><th>Method</th><th>Old tapes only</th><th>With modern recordings</th><th>With published studies too</th></tr></thead><tbody>
          {Object.keys(s.ablation.all).map((k) => <tr key={k}><th>{NAMES[k]}</th><td className="num">{f2(s.ablation.tapes[k])}</td><td className="num">{f2(s.ablation["tapes+modern"][k])}</td><td className="num">{f2(s.ablation.all[k])}</td></tr>)}
        </tbody></table></div>
        <h3>The six candidates, fixed in advance</h3>
        <Ladder rows={["old", "b", "b_trees", "b_trees_size", "average", "full", "mean"].map((k) => [k, s.mae[k]])} />
        <p className="muted small">The lowest error came from: {NAMES[s.lowest_error].toLowerCase()}. When a simpler method was within one standard error, the simpler one was taken: {NAMES[s.winner].toLowerCase()}.</p>
      </Section>}
      {setup && <Section title="Which traits could be trusted">
        <p className="wide">A trait was kept only if two tapes of one species agree well enough. The limit, 0.20, was set before any prediction was made.</p>
        <div className="scroll-x"><table><thead><tr><th>Trait</th><th>Agreement between tapes</th><th>Used</th></tr></thead><tbody>
          {Object.entries(setup).flatMap(([k, q]) => Object.entries(q.repeatability).map(([n, r]) => <tr key={k + n}><th>{k === "whistle" ? "Whistle" : "Pulsed call"}: {n.replace(/_(hz|s)$/, "").replace(/_/g, " ").replace("min", "lowest frequency").replace("max", "highest frequency").replace(/^(start|end|peak)$/, "$1 frequency")}</th><td className="num">{f2(r)}</td><td>{q.traits.includes(n) ? "yes" : "no"}</td></tr>))}
        </tbody></table></div>
      </Section>}
      {g && <Section title="Does the sound generator follow instructions?">
        <p className="wide">Both generators were asked for the calls of tapes they had never heard. The result was measured with the same detector as real recordings, one draw each.</p>
        <div className="scroll-x"><table><thead><tr><th>Call</th><th>Error, first generator</th><th>Error, new generator</th><th>95% interval of the difference</th><th>Tapes</th></tr></thead><tbody>
          {Object.entries(g).map(([k, q]) => <tr key={k}><th>{k === "whistle" ? "Whistles" : "Pulsed calls"}</th><td className="num">{f2(q.error_same_recordings.old)}</td><td className="num">{f2(q.error_same_recordings.new)}</td><td className="num">{range(q.new_minus_old)}</td><td className="num">{q.tapes}</td></tr>)}
        </tbody></table></div>
        <p className="muted small">Following instructions is not proof of realism. A sound can match every number and still not be what an ancestor sounded like.</p>
      </Section>}
    </>
  );
}
