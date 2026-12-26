import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import type { Plugin } from "vite";

/** Tells the page the final name of the ocean's code, so it can be fetched early. */
const early = (): Plugin => {
  let base = "/";
  return {
    name: "early-ocean", apply: "build", configResolved(c) { base = c.base; },
    transformIndexHtml: { order: "post", handler(_, { bundle }) {
      const file = Object.keys(bundle ?? {}).find((f) => /scene-[^/]*\.js$/.test(f));
      return file ? [{ tag: "script", children: `window.__scene = ${JSON.stringify(base + file)};`, injectTo: "head-prepend" }] : [];
    } },
  };
};

export default defineConfig({
  plugins: [react({ jsxImportSource: "#jsx" }), early()],
  server: { port: 5183, proxy: { "/api": "http://127.0.0.1:8017" } },
  test: { environment: "happy-dom", globals: true, setupFiles: "./src/test-setup.ts" },
});
