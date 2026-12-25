import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  server: { port: 5183, proxy: { "/api": "http://127.0.0.1:8017" } },
  test: { environment: "happy-dom", globals: true, setupFiles: "./src/test-setup.ts" },
});
