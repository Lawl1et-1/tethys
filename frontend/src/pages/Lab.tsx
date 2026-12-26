import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { STATIC } from "../api";
import { say } from "../i18n";
import type { Call, EmbeddingMap, Rec, RecView, SpeciesView, Status } from "../api";
import { ProfileChart } from "../components/charts";
import { Player, linearTicks } from "../components/sound";
import { callName, CALLS, Fetching, Section, Select } from "../components/ui";
import { short, value } from "../format";
import { useGet } from "../hooks";

/** On the public site sounds are small files. Slow speeds play a file at another rate; "#r=" tells the player which. */
function ready(id: string, speed: number, rate: number) {
  const at = speed >= 1 ? speed : rate > 48000 ? 0.25 : 1;
  return `${import.meta.env.BASE_URL}audio/${id}_${at}.mp3#r=${speed / at}`;
}

function Recording({ rec, status }: { rec: Rec; status: Status }) {
  const { data, error, retry } = useGet<RecView>(`/api/recordings/${rec.record_id}`);
  if (!data) return <Fetching error={error} retry={retry} what="the recording" />;
  const low = (data.scalars.dominant_hz ?? 1000) < 150;
  const speeds = [{ value: 1, label: "Real speed" }, { value: 4, label: "4× faster, higher" }, { value: 10, label: "10× faster, higher" }, { value: 0.5, label: "Half speed, lower" }, { value: 0.25, label: "Quarter speed, lower" }];
  return (
    <>
      <Player key={rec.record_id} kind="recorded" img={data.spectrogram} waveform={data.waveform} duration={data.duration} ticks={linearTicks(data.fmax)} speeds={speeds} fileName={rec.record_id}
        src={(s) => (STATIC ? ready(rec.record_id, s, data.sample_rate) : `/api/recordings/${rec.record_id}/audio?speed=${s}`)} note={low ? "This animal calls near or below the edge of human hearing. Play it 10× faster to hear the pattern." : undefined} />
      <dl className="facts">
        <div><dt>Archivist's note</dt><dd lang="en">{rec.note ?? "none"}</dd></div>
        <div><dt>Place</dt><dd lang={rec.location ? "en" : undefined}>{rec.location ?? "not recorded"}</dd></div>
        <div><dt>Date</dt><dd>{rec.date?.slice(0, 10) ?? "not recorded"}</dd></div>
        <div><dt>Sample rate</dt><dd>{value(data.sample_rate, "Hz")}, so nothing above {value(data.sample_rate / 2, "Hz")} exists in the file</dd></div>
        {(["dominant_hz", "low_hz", "high_hz", "tonality", "modulation_hz"] as const).map((k) => <div key={k}><dt>{status.features[k].label}</dt><dd>{value(data.scalars[k], status.features[k].unit)}</dd></div>)}
      </dl>
    </>
  );
}

function EmbeddingView({ model, a, b, names, onPick }: { model: string; a: string; b: string; names: Map<string, string>; onPick: (species: string, id: string) => void }) {
  const { data, error, retry } = useGet<EmbeddingMap>(`/api/embeddings/${model}`);
  const pos = useMemo(() => {
    if (!data) return null;
    const xs = data.points.map((p) => p.x), ys = data.points.map((p) => p.y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    return (p: { x: number; y: number }) => [12 + ((p.x - x0) / (x1 - x0)) * 496, 348 - ((p.y - y0) / (y1 - y0)) * 336];
  }, [data]);
  if (!data || !pos) return <Fetching error={error} retry={retry} what="embeddings" />;
  const i = data.species.indexOf(a);
  const ranked = i < 0 ? [] : data.species.map((s, j) => ({ s, v: data.similarity[i][j] })).filter((x) => x.s !== a).sort((x, y) => y.v - x.v);
  const rank = (s: string) => (s === a ? 2 : s === b ? 1 : 0);
  return (
    <div className="two">
      <figure className="chart">
        <svg viewBox="0 0 520 360" role="img" aria-label="Map of recordings placed by neural embedding">
          {[...data.points].sort((p, q) => rank(p.species) - rank(q.species)).map((p) => {
            const [x, y] = pos(p);
            return <circle key={p.id} cx={x} cy={y} r={rank(p.species) ? 4 : 2.2} className={`pt r${rank(p.species)}`} onClick={() => onPick(p.species, p.id)}><title>{`${names.get(p.species)}, ${p.id}`}</title></circle>;
          })}
        </svg>
        <figcaption><span className="key recorded">{names.get(a)}</span>{b && <span className="key second">{names.get(b)}</span>}<span className="muted">Each point is a recording. The two axes keep {((data.explained[0] + data.explained[1]) * 100).toFixed(0)}% of the variation. Click a point to hear it.</span></figcaption>
      </figure>
      <div><h3>Sounds most like {names.get(a)}</h3>
        <ol className="ranked">{ranked.slice(0, 8).map((r) => <li key={r.s}><span>{names.get(r.s)}</span><span className="num">{r.v.toFixed(2)}</span></li>)}</ol>
        <p className="muted small">Cosine similarity between species averages. 1 is identical, 0 unrelated, below 0 opposite.</p></div>
    </div>
  );
}

export default function Lab() {
  const [q, setQ] = useSearchParams();
  const { data: status, error, retry } = useGet<Status>("/api/status");
  const [call, setCall] = useState<Call>("all");
  const [second, setOther] = useState("");
  const [model, setModel] = useState("");
  const [shown, setShown] = useState(12);
  const top = useRef<HTMLDivElement>(null);
  const species = q.get("species") ?? "Orcinus orca", other = second === species ? "" : second;
  const { data: list, error: le, retry: lr } = useGet<Rec[]>(`/api/recordings?species=${encodeURIComponent(species)}&call=${call}`);
  const { data: A, error: ae, retry: ar } = useGet<SpeciesView>(`/api/species/${encodeURIComponent(species)}`);
  const { data: B, error: be, retry: br } = useGet<SpeciesView>(other ? `/api/species/${encodeURIComponent(other)}` : null);
  useEffect(() => setShown(12), [species, call]);
  const names = useMemo(() => new Map(status?.per_species.map((s) => [s.species, s.common_name])), [status]);
  if (!status) return <Fetching error={error} retry={retry} what="the sound library" />;
  const rec = list?.find((r) => r.record_id === q.get("rec")) ?? list?.[0];
  const pick = (s: string, id: string) => { setCall("all"); setQ({ species: s, rec: id }); top.current?.scrollIntoView({ behavior: "smooth" }); };
  const opts = status.per_species.map((s) => [s.species, `${s.common_name} (${s.recordings})`] as [string, string]).sort((a, b) => say(a[1]).localeCompare(say(b[1])));
  const years = status.per_species.flatMap((s) => s.years ?? []);
  const m = model || status.models[0]?.key;
  return (
    <div className="page" ref={top}>
      <header className="page-head"><h1>Acoustic lab</h1><p>Real field recordings of living species, made between {Math.min(...years)} and {Math.max(...years)}, with everything measured from them.</p>
        <div className="tools"><Select label="Species" value={species} onChange={(s) => setQ({ species: s })} options={opts} /><Select label="Sounds" value={call} onChange={setCall} options={CALLS} /></div></header>
      <div className="split lab">
        <div>{rec ? <Recording rec={rec} status={status} /> : list ? <p className="state">{call === "all" ? "There are no recordings of this species." : `No ${callName(call).toLowerCase()} are noted for this species. Choose “All sounds”.`}</p> : <Fetching error={le} retry={lr} what="recordings" />}</div>
        <aside><h2>{names.get(species)}</h2><p><em>{species}</em></p>
          <ul className="reclist">{list?.slice(0, shown).map((r) => <li key={r.record_id}><button aria-current={r.record_id === rec?.record_id} onClick={() => setQ({ species, rec: r.record_id })}><span>{r.call_type ?? "not noted"}, {r.q_duration.toFixed(1)} s</span><span className="muted">{r.date?.slice(0, 4) ?? "undated"} {r.location?.split(",")[0] ?? ""}</span></button></li>)}</ul>
          {list && list.length > shown && <button className="text" onClick={() => setShown(shown + 24)}>Show more of {list.length}</button>}</aside>
      </div>
      <Section title="Compare species" aside={<Select label="With" value={other} onChange={setOther} options={[["", "Choose a second species…"], ...opts.filter((o) => o[0] !== species)]} />}>
        {ae && <Fetching error={ae} retry={ar} what="this species" />}{be && <Fetching error={be} retry={br} what="the second species" />}
        {A && <ProfileChart bands={status.bands} series={[{ label: A.common_name, values: A.profile, kind: "recorded" }, ...(B ? [{ label: B.common_name, values: B.profile, kind: "muted" as const }] : [])]} />}
        {A && <div className="scroll-x"><table><thead><tr><th>Feature</th><th>{A.common_name}</th><th>Range (10–90%)</th>{B && <><th>{B.common_name}</th><th>Range (10–90%)</th></>}</tr></thead>
          <tbody>{Object.entries(status.features).map(([k, f]) => <tr key={k}><th>{f.label}</th>{[A, B].map((s, i) => s && [<td key={`${i}v`} className="num">{value(s.scalars[k].mean, f.unit)}</td>, <td key={`${i}r`} className="num muted">{value(s.scalars[k].p10, f.unit)} to {value(s.scalars[k].p90, f.unit)}</td>])}</tr>)}</tbody></table></div>}
      </Section>
      <Section title="What neural networks hear" aside={status.models.length > 0 && <Select label="Model" value={m} onChange={setModel} options={status.models.map((x) => [x.key, x.label])} />}>
        {m ? <EmbeddingView model={m} a={species} b={other} names={names} onPick={pick} /> : <p className="state">No embeddings yet. Run scripts/embed_audio.py.</p>}
      </Section>
      <Section title="The dataset">
        <p>{status.recordings.toLocaleString("en-GB")} usable recordings from {status.tapes} tapes, chosen from {status.archive_recordings?.toLocaleString("en-GB") ?? "many"} in the archive.{Object.keys(status.rejected).length > 0 && ` Left out: ${Object.entries(status.rejected).map(([k, v]) => `${v} ${k.replace("rejected: ", "")}`).join(", ")}.`}</p>
        <div className="scroll-x"><table><thead><tr><th>Species</th><th>Recordings</th><th>Tapes</th><th>With whistles</th><th>With pulsed calls</th><th>With baleen calls</th><th>Typical sample rate</th><th>Years</th></tr></thead>
          <tbody>{status.per_species.map((s) => <tr key={s.species}><th><button className="text" onClick={() => { setQ({ species: s.species }); top.current?.scrollIntoView({ behavior: "smooth" }); }}>{s.common_name}</button> <em className="muted">{short(s.species)}</em></th><td className="num">{s.recordings}</td><td className="num">{s.tapes}</td><td className="num">{s.whistle}</td><td className="num">{s.pulsed}</td><td className="num">{s.baleen_call}</td><td className="num">{value(s.median_rate, "Hz")}</td><td className="num">{s.years ? s.years[0] === s.years[1] ? s.years[0] : `${s.years[0]}–${s.years[1]}` : "undated"}</td></tr>)}</tbody></table></div>
      </Section>
    </div>
  );
}
