import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { DRAWS, STATIC } from "../api";
import type { Generation, Method, Status, TreeNode } from "../api";
import { NodePicker, reconstructable, title } from "../components/NodePicker";
import { Player, melTicks } from "../components/sound";
import { callName, Fetching, JobProgress, Section, Select, methodOptions } from "../components/ui";
import { age, short, value } from "../format";
import { useGet, useJob } from "../hooks";
import { depthOfAge, ocean } from "../ocean/state";

export default function Listen() {
  const [q, setQ] = useSearchParams();
  const { data: tree, error, retry } = useGet<{ nodes: TreeNode[] }>("/api/tree");
  const { data: status, error: se, retry: sr } = useGet<Status>("/api/status");
  const [method, setMethod] = useState<Method>((q.get("method") ?? "") as Method);
  const [take, setTake] = useState(0);
  const [seed, setSeed] = useState(0);
  const { job, result: g, error: je, busy, start, reset, cancel } = useJob<Generation>("/api/generate");
  const by = useMemo(() => new Map(tree?.nodes.map((n) => [n.id, n])), [tree]);
  const dolphin = (n: TreeNode) => n.calls.includes("whistle") || (status?.ancestor_version === 3 && n.calls.length > 0);
  const ok = tree ? reconstructable(tree.nodes).filter(dolphin) : [];
  const asked = by.get(q.get("node") ?? "");
  const node = ok.find((n) => n.id === asked?.id) ?? ok.find((n) => n.name?.startsWith("Delphinidae")) ?? ok[0];
  useEffect(() => { reset(); setTake(0); }, [node?.id, reset]);
  useEffect(() => { if (node) ocean.set({ depth: depthOfAge(node.age) }); }, [node]);
  // The ocean comes to rest while the graphics card is needed for the sound.
  useEffect(() => { ocean.set({ frozen: busy }); return () => ocean.set({ frozen: false }); }, [busy]);
  const t = g?.takes[take];
  const urls = useMemo(() => (t ? { full: `data:audio/${STATIC ? "mpeg" : "wav"};base64,${t.audio}` } : null), [t]);
  if (!tree || !status) return <Fetching error={error ?? se} retry={() => { if (error) retry(); if (se) sr(); }} what="generative listening" />;
  if (!status.generation.available || !node) return <div className="page"><header className="page-head"><h1>Generative listening</h1></header><p className="state">{status.generation.reason ?? "No suitable ancestor has enough evidence."} Reconstructed features and profiles still work in the Ancestral lab.</p></div>;
  const call = node.calls.find((c) => c === q.get("call")) ?? node.calls[0];
  const v3 = status.ancestor_version === 3, meta = v3 ? status.traits! : status.features, options = methodOptions(status, true), chosen = options.find(([k]) => k === method)?.[0] ?? (v3 ? options[0]?.[0] : "pagel");
  const go = (s: number) => { setSeed(s); setTake(0); start({ node: node.id, method: chosen, call, seed: s }); };
  return (
    <div className="page">
      <header className="page-head"><h1>Generative listening</h1><p>Hear one sound an ancestor could have made. A model invents it to fit the estimated features. Nobody has ever recorded it.</p></header>
      <div className="setup">
        <NodePicker nodes={tree.nodes} value={node.id} asked={q.get("node")} onChange={(id) => setQ({ node: id, call }, { replace: true })} filter={dolphin} />
        <div className="setup-form">
          <Select label="Sound" value={call} onChange={(c) => { setQ({ node: node.id, call: c }, { replace: true }); reset(); }} options={node.calls.map((c) => [c, callName(c)])} />
          <Select label="Method" value={chosen} onChange={(m) => { setMethod(m); reset(); }} options={options} />
          <button className="button warm" disabled={busy} onClick={() => go(seed)}>{busy ? "Generating…" : "Generate a voice"}</button>
          {busy && <button className="button quiet" onClick={cancel}>Cancel</button>}
          {g && !busy && <button className="text" onClick={() => go(seed + 1000)}>Try different random draws</button>}
          <JobProgress job={job} error={je} />
        </div>
      </div>
      {!g && !busy && !je && <p className="state muted">{STATIC ? `Nothing chosen yet. This site plays voices the model made in advance: ${DRAWS} random draws for every ancestor, sound and method.` : "Nothing generated yet. It takes a few seconds."}</p>}
      {g && t && urls && <div className={busy ? "results dim" : "results"}>
        <Section title={title(node)} aside={<div className="takes" role="group" aria-label="Candidates">{g.takes.map((_, i) => <button key={i} aria-pressed={i === take} onClick={() => setTake(i)}>Candidate {String.fromCharCode(65 + i)}</button>)}</div>}>
          <p className="hypo">{g.label}</p>
          <Player key={`${take}-${g.takes[0].misfit}`} kind="hypothetical" img={t.spectrogram} waveform={t.waveform} duration={t.duration} ticks={melTicks(g.mel_centres)} fileName={`hypothetical-${node.id}-${take + 1}`}
            speeds={[{ value: 1, label: "Real speed" }]} src={() => urls.full} />
          <p>{age(g.reconstruction.age)}. {g.reconstruction.evidence_species.length} living descendants with usable values: {g.reconstruction.evidence_species.map(short).join(", ")}.</p>
        </Section>
        <Section title="Does the sound match the estimate?">
          <p className="wide">The sound is measured with the same code as the real recordings. This candidate lands {t.misfit.toFixed(1)} standard deviations from the estimate on average. It is one of the 3 closest of {g.generator.draws} draws.</p>
          <div className="scroll-x"><table><thead><tr><th>Feature</th><th>Estimated ancestor</th><th>This sound</th><th>Gap</th></tr></thead><tbody>{Object.entries(t.features).map(([k, f]) => <tr key={k}><th>{meta[k].label}</th><td className="num">{value(f.target, meta[k].unit)}</td><td className="num">{value(f.achieved, meta[k].unit)}</td><td className={`num${Math.abs(f.deviation_sd ?? 0) > 1.5 ? " off" : ""}`}>{f.deviation_sd == null ? "not measurable" : `${f.deviation_sd > 0 ? "+" : "−"}${Math.abs(f.deviation_sd).toFixed(1)} SD`}</td></tr>)}</tbody></table></div>
        </Section>
        <Section title="Limits of this sound"><ul className="prose">
          <li>The model learned from the calls of living toothed whales. It can only recombine what they do.</li>
          {v3 && <li>{call === "whistle" ? "Length and turns in pitch are borrowed from living oceanic dolphins, because they change too much from tape to tape." : "Length is borrowed from living oceanic dolphins. It was not modelled for pulsed calls."}</li>}
          <li>{v3 ? "Whistles can range from 200 Hz to 22 kHz, pulsed calls from 300 Hz to 20 kHz." : "It covers 100 Hz to 20 kHz."} Echolocation clicks above that are missing.</li>
          <li>Rhythm, repertoire and meaning are not reconstructed. The texture of the sound comes partly from the synthesis itself.</li>
          {g.reconstruction.warnings.map((w) => <li key={w}>{w}</li>)}
        </ul></Section>
      </div>}
    </div>
  );
}
