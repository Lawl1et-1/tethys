import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useLocation } from "react-router-dom";
import type { OceanScene } from "./scene";
import { ocean } from "./state";

/** Phones, software renderers and visitors who asked for less motion get a picture. */
function picture(): boolean {
  if (matchMedia("(max-width: 720px), (pointer: coarse) and (max-width: 1100px)").matches || (navigator.hardwareConcurrency ?? 8) < 4) return true;
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    if (!gl) return true;
    const x = gl.getExtension("WEBGL_debug_renderer_info"), name = x ? String(gl.getParameter(x.UNMASKED_RENDERER_WEBGL)) : "";
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return /swiftshader|llvmpipe|basic render/i.test(name);
  } catch { return true; }
}

/** One canvas behind every page. It is created once and survives navigation. */
export default function Ocean() {
  const ref = useRef<HTMLCanvasElement>(null), scene = useRef<OceanScene | null>(null);
  const s = useSyncExternalStore(ocean.subscribe, ocean.get), { pathname } = useLocation(), home = pathname === "/";
  const [mode, setMode] = useState<"wait" | "live" | "still">("wait");
  useEffect(() => { ocean.set(home ? { scene: "home", depth: 0 } : { scene: "page", depth: 0.25 }); }, [home, pathname]);
  useEffect(() => { scene.current?.set(s); }, [s]);
  // The still picture behind the canvas lives in index.html, so it shows before any script runs.
  useEffect(() => { document.documentElement.dataset.ocean = s.on ? (home ? "home" : "page") : "off"; }, [s.on, home]);
  useEffect(() => {
    if (!s.on) { setMode("wait"); return; }
    if (import.meta.env.MODE === "test") return;
    if (picture()) { setMode("still"); return; }
    let gone = false;
    const quiet = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const start = async () => {
      try {
        const { OceanScene } = await import("./scene");
        if (gone || !ref.current) return;
        const o = (scene.current = new OceanScene(ref.current, ocean.get(), quiet));
        (window as unknown as { __ocean?: OceanScene }).__ocean = o;
        if (!quiet) { await o.start(); if (gone) return; setMode("live"); }
        await o.load();
        if (!gone) setMode("live");
      } catch { if (!gone) setMode("still"); }
    };
    // One frame later, so the words are on screen first.
    const soon = requestAnimationFrame(() => { void start(); });
    return () => { gone = true; cancelAnimationFrame(soon); scene.current?.dispose(); scene.current = null; };
  }, [s.on]);
  return (
    <div className={`ocean ${mode} ${home ? "at-home" : "at-page"}`} aria-hidden="true">
      {s.on && <canvas key="c" ref={ref} />}
    </div>
  );
}

export function OceanSwitch() {
  const { on } = useSyncExternalStore(ocean.subscribe, ocean.get);
  return <button className="ocean-switch" role="switch" aria-checked={on} onClick={() => ocean.set({ on: !on })}><i aria-hidden="true" />Ocean</button>;
}
