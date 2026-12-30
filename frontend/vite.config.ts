import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // Texts are translated as they are drawn: see src/i18n.
  plugins: [react({ jsxImportSource: "@i18n" })],
  resolve: { alias: { "@i18n": new URL("./src/i18n", import.meta.url).pathname } },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
    },
  },
});
