import { useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import type { Img } from "../api";
import { hz } from "../format";

type Kind = "recorded" | "hypothetical";
// Recorded sound is always turquoise, reconstructed sound always sand.
const RAMP: Record<Kind, number[][]> = {
  recorded: [[5, 13, 22], [10, 46, 66], [31, 124, 138], [120, 214, 209], [236, 252, 248]],
  hypothetical: [[12, 12, 18], [58, 40, 38], [142, 100, 64], [228, 184, 122], [255, 246, 226]],
};
export function ramp(kind: Kind, v: number): number[] {
  const r = RAMP[kind], x = Math.min(0.9999, Math.max(0, v)) * (r.length - 1), i = Math.floor(x);
  return r[i].map((a, k) => a + (r[i + 1][k] - a) * (x - i));
}
const decode = (b: string) => Uint8Array.from(atob(b), (c) => c.charCodeAt(0));

export function Spectrogram({ img, kind, ticks, height = 220, progress = 0, onSeek, duration }: {
  img: Img; kind: Kind; ticks: { at: number; label: string }[]; height?: number; progress?: number; onSeek?: (f: number) => void; duration: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current?.getContext("2d");
    if (!c) return;
    const px = decode(img.data), out = c.createImageData(img.cols, img.rows);
    for (let y = 0; y < img.rows; y++) for (let x = 0; x < img.cols; x++) {
      const [r, g, b] = ramp(kind, px[(img.rows - 1 - y) * img.cols + x] / 255);
      out.data.set([r, g, b, 255], (y * img.cols + x) * 4);
    }
    c.putImageData(out, 0, 0);
  }, [img, kind]);
  const seek = (e: MouseEvent<HTMLDivElement>) => {
    const b = e.currentTarget.getBoundingClientRect();
    onSeek?.((e.clientX - b.left) / b.width);
  };
  return (
    <div className="spectro" style={{ height }}>
      <div className="spectro-axis" aria-hidden="true">{ticks.map((t) => <span key={t.label} style={{ bottom: `${t.at * 100}%` }}>{t.label}</span>)}</div>
      <div className="spectro-plot" onClick={seek} style={{ cursor: onSeek ? "crosshair" : undefined }}>
        <canvas ref={ref} width={img.cols} height={img.rows} role="img" aria-label={`Spectrogram, ${duration.toFixed(1)} seconds`} />
        {progress > 0 && <i style={{ left: `${progress * 100}%` }} />}
      </div>
    </div>
  );
}

export function linearTicks(max: number) {
  const step = [20, 50, 100, 200, 500, 1000, 2000, 5000].find((s) => max / s <= 5) ?? 5000;
  return Array.from({ length: Math.floor(max / step) }, (_, i) => ({ at: ((i + 1) * step) / max, label: hz((i + 1) * step) })).filter((t) => t.at < 0.97);
}
export function melTicks(centres: number[]) {
  return [500, 1000, 2000, 5000, 10000].map((f) => {
    const i = centres.findIndex((c) => c >= f);
    return { at: i / centres.length, label: hz(f) };
  });
}

export function Waveform({ data, kind, progress = 0 }: { data: number[]; kind: Kind; progress?: number }) {
  const d = useMemo(() => {
    const n = data.length, up = data.map((v, i) => `${i},${50 - v * 48}`), down = data.map((v, i) => `${i},${50 + v * 48}`).reverse();
    return { n, path: `M${up.join("L")}L${down.join("L")}Z` };
  }, [data]);
  return (
    <svg className={`wave ${kind}`} viewBox={`0 0 ${d.n} 100`} preserveAspectRatio="none" aria-hidden="true">
      <path d={d.path} opacity={0.4} />
      <path d={d.path} style={{ clipPath: `inset(0 ${100 - progress * 100}% 0 0)` }} />
    </svg>
  );
}

/** One player for real and generated sound. Speed changes pitch on purpose. */
export function Player({ src, speeds, duration, img, waveform, ticks, kind, note, fileName }: {
  src: (speed: number) => string; speeds: { value: number; label: string }[]; duration: number; img: Img; waveform: number[];
  ticks: { at: number; label: string }[]; kind: Kind; note?: string; fileName: string;
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [speed, setSpeed] = useState(speeds[0].value);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);
  const [volume, setVolume] = useState(0.8);
  const [loop, setLoop] = useState(false);
  const [error, setError] = useState(false);
  const url = src(speed), rate = +(url.split("#r=")[1] ?? 1), mp3 = /\.mp3#|audio\/mpeg/.test(url.slice(0, 200));
  useEffect(() => { setPlaying(false); setProgress(0); setError(false); }, [url]);
  useEffect(() => { if (audio.current) audio.current.volume = volume; }, [volume]);
  const pace = () => { const a = audio.current; if (a) { a.preservesPitch = false; a.playbackRate = rate; } };
  useEffect(() => {
    if (!playing) return;
    let id = 0;
    const tick = () => {
      const a = audio.current;
      if (a?.duration) setProgress(a.currentTime / a.duration);
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing]);
  const toggle = () => {
    const a = audio.current!;
    if (a.paused) a.play().catch(() => setError(true)); else a.pause();
  };
  const seek = (f: number) => {
    const a = audio.current;
    if (a?.duration) { a.currentTime = f * a.duration; setProgress(f); }
  };
  return (
    <div className={`player ${kind}`}>
      <Spectrogram img={img} kind={kind} ticks={ticks} progress={progress} onSeek={seek} duration={duration} />
      <Waveform data={waveform} kind={kind} progress={progress} />
      <audio ref={audio} src={url} loop={loop} preload="auto" onLoadedMetadata={pace} onPlay={() => { pace(); setPlaying(true); }} onPause={() => setPlaying(false)}
        onEnded={() => { setPlaying(false); setProgress(0); }} onError={() => setError(true)} />
      <div className="transport">
        <button className="play" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
          <svg viewBox="0 0 24 24" aria-hidden="true">{playing ? <path d="M8 5v14M16 5v14" /> : <path d="M8 5l11 7-11 7z" className="solid" />}</svg>
        </button>
        <input type="range" min={0} max={1} step={0.001} value={progress} onChange={(e) => seek(+e.target.value)} aria-label="Position" />
        {/* The digits of this font differ in width: a fixed width keeps the row still while the time runs. */}
        <span className="time" style={{ width: `${(2 * (duration / speed).toFixed(1).length + 4) * 0.61}em` }}>{((progress * duration) / speed).toFixed(1)} / {(duration / speed).toFixed(1)} s</span>
        <label className="inline">Speed
          <select value={speed} onChange={(e) => setSpeed(+e.target.value)}>{speeds.map((s) => <option key={s.value} value={s.value}>{s.label}</option>)}</select>
        </label>
        <label className="inline volume">Volume <input type="range" min={0} max={1} step={0.01} value={volume} onChange={(e) => setVolume(+e.target.value)} /></label>
        <button className={`text${loop ? " on" : ""}`} aria-pressed={loop} onClick={() => setLoop(!loop)}>Loop</button>
        <a className="text" href={url} download={`${fileName}.${mp3 ? "mp3" : "wav"}`}>{mp3 ? "Save MP3" : "Save WAV"}</a>
      </div>
      {error && <p className="error" role="alert">This audio could not be played. Reload the page or pick another sound.</p>}
      {note && <p className="note">{note}</p>}
    </div>
  );
}
