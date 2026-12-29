import { defineConfig } from "vite";
import { rmSync } from "node:fs";
import { resolve } from "node:path";

// public/data/private holds real conversations for local dev (git-ignored).
// Never let a build carry them into dist, wherever dist ends up being hosted.
const dropPrivate = {
  name: "drop-private-data",
  apply: "build",
  closeBundle() {
    rmSync(resolve(__dirname, "dist/data/private"), { recursive: true, force: true });
  },
};

export default defineConfig({
  // relative, so the same build works at a domain root (homelab) or a subpath (GitHub Pages)
  base: "./",
  plugins: [dropPrivate],
  // In dev, /api goes to a local `threads serve` (port 8080) if one is running.
  server: {
    proxy: { "/api": "http://127.0.0.1:8080" },
    fs: { allow: [".."] }, // the shared prompts live in ../pipeline
    // cross-origin isolated, so wasm (Whisper/LLM on CPU) can use threads; on static
    // hosts public/coi-serviceworker.js adds the same headers
    headers: { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" },
  },
  worker: { format: "es" },
  // pre-bundle the ML libs up front: otherwise vite discovers them on the first
  // "process in browser" click and reloads the page mid-run
  optimizeDeps: {
    include: ["@huggingface/transformers", "@mlc-ai/web-llm", "@wllama/wllama", "mediabunny"],
  },
  build: { chunkSizeWarningLimit: 8000 },
});
