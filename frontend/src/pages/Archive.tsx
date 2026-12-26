import { useEffect, useMemo, useRef, useState } from "react";
import { say } from "../i18n";
import { Link } from "react-router-dom";
import { Fetching, Section, Select } from "../components/ui";
import { useGet } from "../hooks";

/** id, species, common name, group, seconds, sample rate, year or date, place, note */
type Row = [string, string, string, string, number, number, string, string, string];
interface Data { groups: Record<string, string>; rows: Row[]; unmeasured: string[]; files: { name: string; url: string; mb: number; what: string }[]; documents: [string, string][]; media: { src: string; title: string }[] }
const BASE = import.meta.env.BASE_URL;

/** Public site only: every other recording, picture, document and file of the project. */
export default function Archive() {
  const { data, error, retry } = useGet<Data>("/api/archive");
  const [group, setGroup] = useState("all"), [species, setSpecies] = useState("all"), [text, setText] = useState(""), [shown, setShown] = useState(30), [on, setOn] = useState("");
  const audio = useRef<HTMLAudioElement>(null);
  useEffect(() => setShown(30), [group, species, text]);
  const names = useMemo(() => [...new Map(data?.rows.map((r) => [r[1], r[2]])).entries()].sort((a, b) => say(a[1]).localeCompare(say(b[1]))), [data]);
  const rows = useMemo(() => { const t = text.trim().toLowerCase(); return (data?.rows ?? []).filter((r) => (group === "all" || r[3] === group) && (species === "all" || r[1] === species) && (!t || `${r[0]} ${r[2]} ${say(r[2])} ${r[1]} ${r[6]} ${r[7]} ${r[8]}`.toLowerCase().includes(t))); }, [data, group, species, text]);
  if (!data) return <Fetching error={error} retry={retry} what="the archive" />;
  const play = (id: string) => {
    const a = audio.current!;
    if (on === id) { a.pause(); setOn(""); return; }
    a.src = `${BASE}audio/${id}_1.mp3`; setOn(id); void a.play().catch(() => setOn(""));
  };
  return (
    <div className="page">
      <header className="page-head"><h1>Archive</h1><p>Every recording and document of the project, open in your browser. Nothing needs to be downloaded.</p></header>
      <Section title={`${data.rows.length.toLocaleString("en-GB")} recordings`}>
        <div className="tools">
          <Select label="Group" value={group} onChange={setGroup} options={[["all", "All groups"], ...Object.entries(data.groups)]} />
          <Select label="Species" value={species} onChange={setSpecies} options={[["all", "All species"], ...names]} />
          <label className="field"><span>Search notes and places</span><input type="search" value={text} onChange={(e) => setText(e.target.value)} /></label>
        </div>
        <p className="muted" role="status">{rows.length.toLocaleString("en-GB")} found</p>
        <audio ref={audio} onEnded={() => setOn("")} />
        <div className="scroll-x"><table><thead><tr><th scope="col">Listen</th><th scope="col">Animal</th><th scope="col">Date</th><th scope="col">Place</th><th scope="col">Note</th></tr></thead><tbody>
          {rows.slice(0, shown).map((r) => <tr key={r[0]}>
            <td><button className="text" aria-label={`${on === r[0] ? "Stop" : "Play"} ${r[2]}, ${r[0]}`} onClick={() => play(r[0])}>{on === r[0] ? "Stop" : "Play"}</button> <span className="muted">{r[4].toFixed(1)} s</span></td>
            <td>{r[3] === "main" && !data.unmeasured.includes(r[0]) ? <Link to={`/lab?species=${encodeURIComponent(r[1])}&rec=${r[0]}`}>{r[2]}</Link> : r[2]}<br /><em className="muted">{r[1]}</em></td><td>{r[6] || "not recorded"}</td><td lang={r[7] ? "en" : undefined}>{r[7] || "not recorded"}</td><td className="archive-note" lang="en">{r[8]}</td></tr>)}
        </tbody></table></div>
        {rows.length > shown && <button className="button quiet" onClick={() => setShown(shown + 60)}>Show more</button>}
      </Section>
      <Section title="Films and pictures"><div className="gallery">{data.media.map((m) => <figure key={m.src}>{/\.(mp4|webm)$/.test(m.src) ? <video src={`${BASE}media/${m.src}`} controls muted preload="none" poster={`${BASE}ocean/still.webp`} /> : <img src={`${BASE}media/${m.src}`} alt={m.title} loading="lazy" />}<figcaption>{m.title}</figcaption></figure>)}</div></Section>
      <Section title="Documents and results"><ul className="links">{data.documents.map(([t, u]) => <li key={u}><a href={u}>{t}</a></li>)}</ul></Section>
      <Section title="Original files"><p>Only for people who want to work with the data. The site uses none of these.</p><ul className="links">{data.files.map((f) => <li key={f.url}><a href={f.url}>{f.name}</a> <span className="muted">{f.mb} MB. {f.what}</span></li>)}</ul></Section>
      <p className="note">Whale recordings: Watkins Marine Mammal Sound Database, Woods Hole Oceanographic Institution and New Bedford Whaling Museum. Modern dolphin clips: R. Diamant, J. Jerinić, A. Scheinin and Y. Zuriel, CC BY 4.0. Models in the ocean, both CC BY 4.0 and changed for this project: <a href="https://sketchfab.com/3d-models/5a6a09f1c27e4d0f890f2a30c10d7a81">"High-Poly Humbpack Whale"</a> by K9239 and <a href="https://sketchfab.com/3d-models/orca-db32f6164828462eaf8d3fe87c0aad85">"ORCA"</a> by Cenker Turhan.</p>
    </div>
  );
}
