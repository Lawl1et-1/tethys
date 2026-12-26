import { useCallback, useEffect, useRef, useState } from "react";
import { get, run, type Job } from "./api";

export function useGet<T>(url: string | null) {
  const [s, set] = useState<{ data: T | null; error: string | null; url: string | null }>({ data: null, error: null, url: null });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!url) return;
    let live = true;
    get<T>(url).then(
      (data) => live && set({ data, error: null, url }),
      (e: Error) => live && set({ data: null, error: e.message, url }),
    );
    return () => { live = false; };
  }, [url, attempt]);
  const current = s.url === url;
  return { data: current ? s.data : null, error: current ? s.error : null, retry: () => setAttempt((a) => a + 1) };
}

export function useJob<T>(url: string) {
  const [job, setJob] = useState<Job<T> | null>(null);
  const [result, setResult] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const ctl = useRef<AbortController | null>(null);
  const reset = useCallback(() => {
    ctl.current?.abort();
    setJob(null); setResult(null); setError(null); setBusy(false);
  }, []);
  const start = useCallback(async (body: unknown) => {
    ctl.current?.abort();
    const c = (ctl.current = new AbortController());
    setBusy(true); setError(null); setJob(null);
    try {
      const r = await run<T>(url, body, (j) => !c.signal.aborted && setJob(j), c.signal);
      if (!c.signal.aborted) setResult(r);
    } catch (e) {
      if (!c.signal.aborted) { setError((e as Error).message); setResult(null); }
    } finally {
      if (!c.signal.aborted) setBusy(false);
    }
  }, [url]);
  const cancel = useCallback(() => { ctl.current?.abort(); setBusy(false); setJob(null); }, []);
  useEffect(() => () => ctl.current?.abort(), []);
  return { job, result, error, busy, start, reset, cancel };
}
