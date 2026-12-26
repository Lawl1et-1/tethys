/** Typed client. Every number shown in the app arrives through here. */
/** Estimates of version 3 are keyed by model name, older ones by method. */
export type Method = string & {};
type OldMethod = "brownian" | "pagel" | "ou" | "weighted" | "nearest" | "global";
export type Call = "all" | "whistle" | "pulsed" | "baleen_call";
export interface Img { rows: number; cols: number; data: string }
export interface TreeNode {
  id: string; parent: string | null; age: number; species: string | null; name: string | null;
  common_name: string | null; sampled: number; total: number; reconstruct: boolean; blocked?: string | null; calls: Call[]; used?: boolean;
}
export interface Status {
  recordings: number; species: number; tapes: number; archive_recordings: number | null;
  rejected: Record<string, number>; source: { name: string; repo: string }; tree: Record<string, string>;
  models: { key: string; label: string }[]; methods: Record<OldMethod, string>; ancestor_version?: number; ancestor_models?: { key: string; label: string; live: boolean }[]; traits?: Record<string, { label: string; unit: string }>;
  features: Record<string, { label: string; unit: string }>; bands: number[];
  generation: { available: boolean; reason: string | null };
  per_species: { species: string; common_name: string; recordings: number; tapes: number; whistle: number; pulsed: number; baleen_call: number; median_rate: number; years: [number, number] | null }[];
}
export interface Rec {
  record_id: string; session: string; species: string; call_type: string | null; note: string | null; date: string | null;
  location: string | null; q_duration: number; q_sample_rate: number; dominant_hz: number;
}
export interface RecView {
  record_id: string; duration: number; sample_rate: number; fmin: number; fmax: number; waveform: number[]; spectrogram: Img;
  profile: (number | null)[]; scalars: Record<string, number | null>;
}
export interface SpeciesView {
  species: string; common_name: string; recordings: number; tapes: number; call_types: Record<string, number>;
  scalars: Record<string, { mean: number; p10: number; p90: number }>; profile: (number | null)[];
}
export interface Feature {
  value: number | null; low: number | null; high: number | null; confidence: "constrained" | "weak" | "unconstrained" | null;
  living: { species: string; value: number | null }[];
}
export interface Reconstruction {
  version?: 3; live?: boolean; evidence?: { species: string; units: number; descendant: boolean; sources: string[] }[]; not_estimated?: Record<string, number>;
  node: string; name: string | null; age: number; method: Method; method_label: string; model: string; call: Call;
  descendants: string[]; peer_group: string; evidence_species: string[]; features: Record<string, Feature>;
  profile: { mean: (number | null)[]; low: (number | null)[]; high: (number | null)[] };
  weights: { species: string; weight: number; descendant: boolean }[];
  embedding: { dimensions: number; strength: number; nearest: { species: string; similarity: number }[] }; warnings: string[]; clicks: { source: string; species: { species: string; low: number; high: number }[] };
}
export interface Take {
  audio: string; duration: number; waveform: number[]; spectrogram: Img; misfit: number;
  features: Record<string, { achieved: number | null; target: number | null; deviation_sd: number | null }>;
}
export interface Generation { reconstruction: Reconstruction; takes: Take[]; mel_centres: number[]; label: string; generator: { recordings?: number; draws: number; version?: number } }
export interface Score { mae: number; rmse: number; profile_rmse_db: number; cosine?: number; rank?: number; n_candidates?: number; cover_80?: number }
export interface Validation {
  species: string; common_name: string; evidence_species: number; actual_profile: (number | null)[];
  nearest: { species: string; split_age: number }[];
  methods: Record<string, { label: string; score: Score; profile: (number | null)[];
    features: Record<string, { predicted: number | null; actual: number | null; low: number | null; high: number | null }> }>;
}
export interface LooRow { mae: number; mae_ci: [number, number]; vs_nearest_ci: [number, number]; vs_global_ci: [number, number]; vs_equipment_ci: [number, number]; cosine: number | null; rank: number | null; cover_80: number | null; profile_rmse_db: number }
export interface Experiments {
  v3?: V3;
  loo: Record<string, Record<string, { species: number; methods: Record<string, LooRow>; per_species: Record<string, string | number>[] }>>;
  clade: Record<string, Record<string, LooRow>>; ceiling: Record<string, { mae: number; cosine: number; species: number }>;
  permutation: Record<string, Record<string, { method: string; n_permutations: number; n_species: number; mae: number; mae_null_mean: number; mae_p: number; cosine: number; cosine_null_mean: number; cosine_p: number }>>;
}
export interface Paired { diff: number; se: number; t95: [number, number]; boot95: [number, number]; sign_flip_p: number; n: number }
export type Cover = Record<string, { covered: number; width_sd: number }>;
export interface V3 {
  final?: {
    winner: string; species: string[]; mae: Record<string, number>; winner_minus_old: Paired; gain_percent: number; goal_met: boolean; used_in_app: string; ceiling: number;
    share_of_reachable_gain: Record<string, number>; winner_minus_mean: Paired; old_minus_mean: Paired; tree_minus_equipment: Paired; both_minus_equipment: Paired;
    by_kind: Record<string, Record<string, number>>; permutation: { model: string; real: number; shuffled_mean: number; p: number; n: number };
    noise_only: Record<string, number | Paired>; coverage: Record<string, Cover>; by_species: Record<string, Record<string, number>>;
  };
  selection?: { winner: string; lowest_error: string; species: number; mae: Record<string, number>; against_old: Record<string, Paired>; ablation: Record<string, Record<string, number>> };
  generator?: Record<string, { recordings: number; tapes: number; call_found: { new: number; old: number }; error_same_recordings: { new: number; old: number }; new_minus_old: Paired }>;
  unselected?: Record<string, Paired>;
  setup?: Record<string, { repeatability: Record<string, number>; traits: string[]; species: string[] }>;
}
export interface EmbeddingMap { model: string; explained: number[]; points: { id: string; species: string; x: number; y: number }[]; species: string[]; similarity: number[][] }
export interface Job<T> { id: string; state: "queued" | "running" | "done" | "failed" | "cancelled"; part?: number | null; stages: { label: string; at: number }[]; result: T | null; error: string | null; seconds: number | null }

export class ApiError extends Error {}

/** The public site has no server: every answer was saved in advance by scripts/build_static.py. */
export const STATIC = import.meta.env.VITE_STATIC === "1";
const file = (url: string) => `${import.meta.env.BASE_URL}data/${decodeURIComponent(url.replace("/api/", "")).replace(/[^A-Za-z0-9.-]+/g, "_")}.json`;
/** How many random draws of each voice were made in advance. */
export const DRAWS = 6;
async function saved<T>(url: string): Promise<T> {
  const r = await fetch(file(url)).catch(() => null);
  if (!r?.ok) throw new ApiError("This result is not part of the public site. Run the app on your computer to compute it.");
  const answer = await r.json();
  if (answer?.refused) throw new ApiError(answer.refused);
  return answer as T;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  if (STATIC) return saved<T>(url);
  let r: Response;
  try {
    r = await fetch(url, init);
  } catch {
    throw new ApiError("The analysis server is not answering. Start it with: uvicorn backend.main:app --port 8017");
  }
  const body = await r.json().catch(() => null);
  if (!r.ok) {
    const d = body?.detail;
    throw new ApiError(typeof d === "string" ? d : r.status >= 500 ? "The analysis server is not running or failed. Check its log." : `Request refused (${r.status}).`);
  }
  return body as T;
}

const cache = new Map<string, Promise<unknown>>();
export function get<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    const p = request<T>(url);
    p.catch(() => cache.delete(url)); // failures can be retried
    cache.set(url, p);
  }
  return cache.get(url) as Promise<T>;
}

/** Start a job and follow its real stages until it ends. */
export async function run<T>(url: string, body: unknown, onStage: (j: Job<T>) => void, signal: AbortSignal): Promise<T> {
  if (STATIC) {
    const { model: _, ...b } = body as Record<string, string | number>;
    if (typeof b.seed === "number") b.seed = (b.seed / 1000) % DRAWS;
    return saved<T>(`${url}_${["node", "species", "method", "call", "seed"].filter((k) => k in b).map((k) => b[k]).join("_")}`);
  }
  const { job } = await request<{ job: string }>(url, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  // Leaving the page or pressing Cancel stops the work on the server too.
  const stop = () => { void fetch(`/api/jobs/${job}/cancel`, { method: "POST", keepalive: true }).catch(() => undefined); };
  signal.addEventListener("abort", stop, { once: true });
  try {
  for (;;) {
    const j = await request<Job<T>>(`/api/jobs/${job}`, { signal });
    if (signal.aborted) throw new DOMException("aborted", "AbortError");
    onStage(j);
    if (j.state === "done") return j.result as T;
    if (j.state === "cancelled") throw new DOMException("cancelled", "AbortError");
    if (j.state === "failed") throw new ApiError(j.error ?? "The job failed.");
    await new Promise((r) => setTimeout(r, 120));
  }
  } finally { signal.removeEventListener("abort", stop); }
}
