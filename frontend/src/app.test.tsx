import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, expect, test, vi } from "vitest";
import type { Call, LooRow, TreeNode } from "./api";
import { depth } from "./components/charts";
import { layout } from "./components/Tree";
import { ramp } from "./components/sound";
import { hz, value } from "./format";
import { lang, say } from "./i18n";
import Ancestors from "./pages/Ancestors";
import { verdict } from "./pages/Validation";

// Synthetic values for interface tests only.
const n = (id: string, parent: string | null, age: number, species: string | null, sampled: number, total: number, extra = {}): TreeNode =>
  ({ id, parent, age, species, name: null, common_name: species, sampled, total, reconstruct: !species && sampled > 1, calls: ["whistle", "pulsed"] as Call[], ...extra });
const NODES = [n("r", null, 30, null, 2, 3, { name: "Root clade" }), n("a", "r", 10, null, 1, 2), n("x", "a", 0, "X x", 1, 1), n("y", "a", 0, "Y y", 0, 1), n("z", "r", 0, "Z z", 1, 1)];
const opts = { collapsed: new Set<string>(), onlySampled: false, spacing: 10, depth: 300 };

test("tree puts living species at the surface and the root at the bottom", () => {
  const t = layout(NODES, opts);
  expect(t.all.filter((p) => p.species).every((p) => p.y === 0)).toBe(true);
  expect(t.root!.y).toBe(300);
});
test("hiding unsampled species removes splits that only they defined", () => {
  const ids = layout(NODES, { ...opts, onlySampled: true }).all.map((p) => p.id).sort();
  expect(ids).toEqual(["r", "x", "z"]);
});
test("collapsing hides descendants", () => {
  expect(layout(NODES, { ...opts, collapsed: new Set(["a"]) }).all.map((p) => p.id)).not.toContain("x");
});
test("missing values are never shown as numbers", () => {
  expect(value(null, "Hz")).toBe("no data");
  expect(value(NaN, "s")).toBe("no data");
  expect(hz(12000)).toBe("12 kHz");
});
test("profile levels spread over the whole chart", () => {
  expect([5, 0, -20, -60, -90].map(depth).map((v) => +v.toFixed(3))).toEqual([0, 0.077, 0.385, 1, 1]);
});
test("recorded and hypothetical sound use different colours", () => {
  expect(ramp("recorded", 0.7)).not.toEqual(ramp("hypothetical", 0.7));
});

const row = (mae: number, ci: [number, number]): LooRow => ({ mae, mae_ci: [0, 1], vs_nearest_ci: ci, vs_global_ci: ci, vs_equipment_ci: ci, cosine: 0, rank: 1, cover_80: 0.8, profile_rmse_db: 1 });
test("verdict claims nothing when intervals include zero", () => {
  const v = verdict({ pagel: row(0.8, [-0.1, 0.1]), global: row(0.85, [0, 0]), nearest: row(0.9, [0, 0]), equipment: row(0.8, [0, 0]) });
  expect(v.join(" ")).not.toMatch(/beats/);
  expect(v[2]).toMatch(/how animals were recorded/);
});
test("verdict reports a clear win", () => {
  expect(verdict({ pagel: row(0.5, [-0.4, -0.2]), global: row(1, [0, 0]), nearest: row(1, [0, 0]), equipment: row(1, [0, 0]) })[0]).toMatch(/beats .* 50% less error/);
});

const reply = (body: unknown, status = 200) => Promise.resolve(new Response(JSON.stringify(body), { status }));
let posted: unknown[] = [];
beforeEach(() => {
  posted = [];
  vi.stubGlobal("fetch", vi.fn((url: string, init?: RequestInit) => {
    if (url === "/api/tree") return reply({ nodes: NODES });
    if (url === "/api/status") return reply({ methods: { pagel: "Pagel", global: "Average" }, models: [{ key: "clap", label: "CLAP" }], per_species: [], features: {}, bands: [50, 100] });
    if (init?.method === "POST") { posted.push(JSON.parse(init.body as string)); return reply({ job: "j1" }, 202); }
    return reply({ id: "j1", state: "failed", stages: [{ label: "Averaging living species", at: 0 }], result: null, error: "Too little evidence.", seconds: 0.1 });
  }));
});
test("reconstruct sends a real request and shows the server's own error", async () => {
  render(<MemoryRouter><Ancestors /></MemoryRouter>);
  await userEvent.click(await screen.findByRole("button", { name: "Reconstruct" }));
  await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("Too little evidence."));
  expect(posted).toEqual([{ node: "r", method: "pagel", call: "whistle", model: "clap" }]);
});

test("French: sentences, numbers and lists are translated, unknown text stays", () => {
  const { unmount } = render(<p>Lived about {"12.5 million years ago"}. {3} of its {1261} living descendants have recordings here.</p>);
  expect(screen.getByText(/Lived about 12.5/)).toBeTruthy(); unmount();
  lang.set("fr");
  try {
    render(<><p>Lived about {"12.5 million years ago"}. {3} of its {7} living descendants have recordings here.</p><p>This page does not exist. <a href="/">Back to the surface</a></p><dd lang="en">Whistles</dd></>);
    expect(screen.getByText("A vécu il y a 12,5 millions d'années environ. 3 de ses 7 descendants vivants ont des enregistrements ici.")).toBeTruthy();
    expect(screen.getByText("Retour à la surface").parentElement!.textContent).toBe("Cette page n'existe pas. Retour à la surface");
    expect(screen.getByText("Whistles")).toBeTruthy(); // the archivists' own words are kept
    expect(say("1,261")).toBe("1\u202f261"); expect(say("0.35")).toBe("0,35");
    expect(say("Killer whale, Narwhal")).toBe("Orque, Narval"); expect(say("AA1A moan.")).toBe("AA1A moan.");
  } finally { lang.set("en"); }
});
