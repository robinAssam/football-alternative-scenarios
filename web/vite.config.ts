import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // In development the page runs on its own server and passes API calls on.
  server: { proxy: { "/clips": "http://127.0.0.1:8000" } },
});
