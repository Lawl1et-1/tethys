/** What the pages ask of the ocean. The scene reads this; React never waits for it. */
export interface OceanState {
  on: boolean; // the visitor's switch
  scene: "home" | "page";
  depth: number; // 0 near the surface, 1 in the dark
  frozen: boolean; // a sound is being generated
}

const KEY = "ancestral-voice-ocean";
const saved = () => { try { return localStorage.getItem(KEY) !== "off"; } catch { return true; } };
let state: OceanState = { on: saved(), scene: "home", depth: 0, frozen: false };
const listeners = new Set<() => void>();

export const ocean = {
  get: () => state,
  subscribe: (f: () => void) => { listeners.add(f); return () => { listeners.delete(f); }; },
  set(p: Partial<OceanState>) {
    if (Object.entries(p).every(([k, v]) => state[k as keyof OceanState] === v)) return;
    state = { ...state, ...p };
    if (p.on !== undefined) try { localStorage.setItem(KEY, p.on ? "on" : "off"); } catch { /* private window */ }
    listeners.forEach((f) => f());
  },
};

/** Older ancestors live deeper. 55 million years, the oldest split in the tree, is the bottom. */
export const depthOfAge = (age: number) => 0.25 + 0.75 * Math.min(1, Math.sqrt(Math.max(0, age) / 40));
