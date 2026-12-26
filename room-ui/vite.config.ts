import { defineConfig } from "vite";

export default defineConfig({
  base: "/room/",
  build: {
    outDir: "../static/room",
    emptyOutDir: true
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000"
    }
  }
});
