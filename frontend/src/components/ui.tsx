import type { ReactNode } from "react";
import type { Call, Job, Method, Status } from "../api";

export function Fetching({ error, retry, what }: { error: string | null; retry: () => void; what: string }) {
  return error
    ? <div className="state" role="alert"><p>{error}</p><button onClick={retry}>Try again</button></div>
    : <p className="state muted" role="status">Loading {what}…</p>;
}

/** Shows the stages the server actually reached, with their real timings. */
export function JobProgress({ job, error }: { job: Job<unknown> | null; error: string | null }) {
  if (error) return <p className="error" role="alert">{error}</p>;
  if (!job) return null;
  const done = job.state === "done";
  return (<>
    {!done && job.part != null && <div className="progress" role="progressbar" aria-label="Progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(job.part * 100)}><i style={{ transform: `scaleX(${job.part})` }} /></div>}
    <ol className="stages" role="status" aria-label="Progress">
      {job.stages.map((s, i) => {
        const last = i === job.stages.length - 1 && !done;
        const end = job.stages[i + 1]?.at ?? job.seconds;
        return <li key={i} className={last ? "now" : ""}>{s.label}<span>{end != null ? `${Math.max(0, end - s.at).toFixed(2)} s` : "running"}</span></li>;
      })}
      {job.state === "queued" && <li className="now">Waiting for the analysis worker</li>}
    </ol>
  </>);
}

export function Select<T extends string>({ label, value, onChange, options, disabled }: { label: string; value: T; onChange: (v: T) => void; options: [T, string][]; disabled?: boolean }) {
  return (
    <label className="field"><span>{label}</span>
      <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value as T)}>{options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
    </label>
  );
}
export const CALLS: [Call, string][] = [["all", "All sounds"], ["whistle", "Whistles"], ["pulsed", "Pulsed calls"], ["baleen_call", "Baleen calls"]];
export const callName = (c: Call) => CALLS.find(([k]) => k === c)?.[1] ?? c;
export const methodOptions = (s: Status, statistical = false): [Method, string][] => s.ancestor_version === 3
  ? (s.ancestor_models ?? []).map((m) => [m.key, m.live ? `In use: ${m.label.replace(", version 1 tree", "")}` : m.label])
  : (Object.entries(s.methods) as [Method, string][]).filter(([k]) => !statistical || ["brownian", "pagel", "ou"].includes(k));

export function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return <section className="block"><header><h2>{title}</h2>{aside}</header>{children}</section>;
}
