// In-browser pipeline worker: transcribe -> speakers -> topics, all on this device.
// Models download once from Hugging Face (weights only) and are cached by the browser;
// the recording itself never leaves the page.

import { pipeline, AutoProcessor, AutoModelForXVector, env } from "@huggingface/transformers";
import { CreateMLCEngine } from "@mlc-ai/web-llm";
import { Wllama } from "@wllama/wllama";
import wllamaWasm from "@wllama/wllama/esm/wasm/wllama.wasm?url";
import prompts from "../../../pipeline/threads_pipeline/prompts.json";
import * as C from "./core.js";

env.allowLocalModels = false;
const SR = 16000;

const post = (stage, frac, message = "") => self.postMessage({ type: "progress", stage, frac, message });
const eta = (t0, frac) => (frac > 0.02 ? ` · ~${Math.max(1, Math.round(((Date.now() - t0) / frac) * (1 - frac) / 60000))} min left` : "");

// A real GPU, or null. Software adapters (SwiftShader, "fallback" adapters) count
// as no GPU: Chrome hands one out on many Linux setups, and running Whisper and an
// LLM on it would take hours. id names the GPU, to remember one that failed.
async function realGPU() {
  try {
    const a = await navigator.gpu?.requestAdapter();
    if (!a) return null;
    const i = a.info || {};
    if (a.isFallbackAdapter || i.isFallbackAdapter || /swiftshader|llvmpipe|lavapipe|software/i.test(`${i.vendor} ${i.architecture} ${i.description}`)) return null;
    return { f16: a.features.has("shader-f16"), id: `${i.vendor || "?"}/${i.architecture || "?"}/${i.description || ""}` };
  } catch { return null; }
}

const dlProgress = (stage) => (p) => {
  if (p.status === "progress" && p.total) post(stage, 0, `downloading ${p.file} ${(100 * p.loaded / p.total).toFixed(0)}%`);
};

// --- transcription: Whisper with word timestamps, in 30 s chunks for progress ------
async function transcribe(audio, o, gpu) {
  const asr = await pipeline("automatic-speech-recognition", o.whisper, {
    device: gpu ? "webgpu" : "wasm",
    // fp16 encoder: 1.5x faster than fp32, same text. Keep the q4 decoder: fp16 there
    // was 7x slower, and batching chunks was slower too (Intel iGPU, Dec 2026).
    dtype: gpu ? { encoder_model: gpu.f16 ? "fp16" : "fp32", decoder_model_merged: "q4" } : "q8",
    progress_callback: dlProgress("transcribe"),
  });
  // English-only checkpoints (*.en) refuse language/task options
  const gen = /\.en(_|$)/.test(o.whisper.split("/").pop())
    ? { return_timestamps: "word" }
    : { return_timestamps: "word", language: o.language, task: "transcribe" };
  const chunk = 30 * SR, out = [], t0 = Date.now();
  for (let off = 0; off < audio.length; off += chunk) {
    const piece = audio.subarray(off, Math.min(audio.length, off + chunk));
    if (piece.length < SR / 2) break;
    const r = await asr(piece, gen);
    const base = off / SR;
    const words = (r.chunks || [])
      .filter((c) => c.timestamp && c.timestamp[0] != null)
      .map((c) => ({ start: base + c.timestamp[0], end: base + (c.timestamp[1] ?? c.timestamp[0] + 0.3), word: c.text.startsWith(" ") ? c.text : " " + c.text }));
    if (words.length) out.push({ start: words[0].start, end: words[words.length - 1].end, text: r.text.trim(), words });
    const frac = Math.min(1, (off + chunk) / audio.length);
    post("transcribe", frac, `${C.fmt(Math.min(audio.length / SR, base + 30))} of ${C.fmt(audio.length / SR)}${eta(t0, frac)}`);
  }
  await asr.dispose?.();
  return out;
}

// --- speakers: one voice embedding per piece of speech, then k-means ---------------
async function speakers(audio, transcript, k, gpu) {
  const ps = C.pieces(transcript);
  if (k <= 1 || ps.length < 2) return [];
  const id = "Xenova/wavlm-base-plus-sv";
  const proc = await AutoProcessor.from_pretrained(id, { progress_callback: dlProgress("speakers") });
  const model = await AutoModelForXVector.from_pretrained(id, { device: gpu ? "webgpu" : "wasm", dtype: "fp32", progress_callback: dlProgress("speakers") });
  const embs = [], t0 = Date.now();
  for (let i = 0; i < ps.length; i++) {
    const [a, b] = ps[i];
    const mid = (a + b) / 2, half = Math.max((b - a) / 2, 0.75);
    const seg = audio.subarray(Math.max(0, Math.floor((mid - half) * SR)), Math.floor((mid + half) * SR));
    const { embeddings } = await model(await proc(seg));
    embs.push(Array.from(embeddings.data));
    if (i % 10 === 0) post("speakers", (i + 1) / ps.length, `${i + 1} of ${ps.length} pieces${eta(t0, (i + 1) / ps.length)}`);
  }
  await model.dispose?.();
  return C.labelPieces(ps, embs, k);
}

// --- topic model engines ------------------------------------------------------------
// Both answer ask(system, user, schema, max_tokens) with a JSON object, constrained by
// the schema's grammar, so the rest of the tracker doesn't care which one runs.

const GPU_MODELS = { standard: "Qwen3-4B-q4f16_1-MLC", light: "Qwen3-1.7B-q4f16_1-MLC" };
// Q4_0: the fastest 4-bit format for llama.cpp on CPU
const CPU_MODELS = {
  light: { repo: "unsloth/Qwen3-1.7B-GGUF", file: "Qwen3-1.7B-Q4_0.gguf" },
  standard: { repo: "unsloth/Qwen3-4B-Instruct-2507-GGUF", file: "Qwen3-4B-Instruct-2507-Q4_0.gguf" },
};
const gpuLost = (e) => /device was lost|disposed|deleted|mapAsync|GPU stopped/i.test(String(e?.message || e));

// GPU: WebLLM. ~2.3 GB on first use; a dropped shard fails the load, but finished
// shards stay cached, so retrying resumes where it stopped.
async function gpuEngine(size) {
  const model = GPU_MODELS[size] || GPU_MODELS.standard;
  let engine, best = 0;
  for (let attempt = 1; ; attempt++) {
    let reached = 0;
    try {
      engine = await CreateMLCEngine(model, {
        initProgressCallback: (r) => {
          reached = Math.max(reached, r.progress);
          post("model", r.progress, r.text.replace(/\[.*?\]\s*/, "").replace(/\. It can take a while.*$/, ""));
        },
      }, { context_window_size: 8192 });
      break;
    } catch (e) {
      const msg = String(e?.message || e);
      if (!/network|fetch|Cache/i.test(msg)) throw e;
      if (reached > best + 0.01) { best = reached; attempt = 1; } // got further: start the count over
      if (attempt > 5) throw new Error(`model download keeps failing (${msg}); check the connection and try again: finished parts are kept`);
      const wait = [5, 15, 30, 60, 60][attempt - 1];
      console.warn("model download interrupted:", msg, `retry in ${wait}s`);
      post("model", best, `download interrupted, retrying in ${wait}s`);
      await new Promise((r) => setTimeout(r, wait * 1000));
    }
  }
  return {
    name: `GPU · ${model}`,
    // No enable_thinking flag: WebLLM implements `false` by pre-filling an empty
    // <think></think> block, which the JSON grammar rejects. The grammar alone
    // forces the reply to start with "{", so Qwen3 can't think anyway.
    async ask(system, user, schema, max_tokens, temperature = 0.2) {
      const r = await engine.chat.completions.create({
        messages: [{ role: "system", content: system }, { role: "user", content: user }],
        temperature, max_tokens,
        response_format: { type: "json_object", schema: JSON.stringify(schema) },
      });
      return JSON.parse(r.choices[0].message.content);
    },
    close: () => engine.unload().catch(() => {}),
  };
}

// CPU: llama.cpp compiled to WebAssembly (wllama). Works without any GPU; uses all
// cores when the page is cross-origin isolated (coi-serviceworker), else one.
async function cpuEngine(size) {
  const m = CPU_MODELS[size] || CPU_MODELS.light;
  const wl = new Wllama({ default: wllamaWasm }, { suppressNativeLog: true });
  await wl.loadModelFromHF({ repo: m.repo, file: m.file }, {
    n_ctx: 8192, n_gpu_layers: 0,
    progressCallback: ({ loaded, total }) => total && post("model", loaded / total, `downloading the topic model (CPU) ${(100 * loaded / total).toFixed(0)}%`),
  });
  return {
    name: `CPU · ${m.file}${wl.isMultithread() ? "" : " · single thread"}`,
    async ask(system, user, schema, max_tokens, temperature = 0.2) {
      const r = await wl.createChatCompletion({
        messages: [{ role: "system", content: system }, { role: "user", content: user }],
        temperature, max_tokens,
        response_format: { type: "json_schema", json_schema: { name: "answer", schema, strict: true } },
        chat_template_kwargs: { enable_thinking: false },
      });
      return JSON.parse(r.choices[0].message.content);
    },
    close: () => wl.exit().catch(() => {}),
  };
}

// Pick the engine: "auto" uses the GPU unless it failed here before, and falls back
// to the CPU if it misbehaves; "gpu:<size>" / "cpu:<size>" force one.
async function startEngine(o, gpu) {
  const [where, size] = (o.llm || "auto").split(":");
  if (where === "cpu" || (where === "auto" && (!gpu || o.gpuBad?.includes(gpu.id))))
    return cpuEngine(size || "light");
  if (!gpu) throw new Error("No usable GPU in this browser. Choose a CPU topic model under + New → Advanced.");
  try {
    return await gpuEngine(size || "standard");
  } catch (e) {
    if (where !== "auto") throw e;
    console.warn("GPU topic model failed to load:", e?.message || e);
    post("model", 0, "the GPU can't load the topic model, switching to the CPU");
    return cpuEngine("light");
  }
}

// Some GPU/driver combinations (seen: Intel iGPUs on Linux) handle short prompts but
// return garbage or hang on real ones, so in auto mode every GPU answer is guarded:
// a hang, a lost device, or output the JSON grammar rejects means "use the CPU".
const GPU_CALL_LIMIT_MS = 120000;
const gpuBroken = (e) => gpuLost(e) || /grammar matcher|timed out/i.test(String(e?.message || e));
const withLimit = (p, ms) => Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error("GPU call timed out")), ms))]);

// --- topics: the same per-minute tracker as the server ---------------------------
async function topics(utts, speakerMap, o, gpu) {
  let engine = await startEngine(o, gpu);
  const auto = (o.llm || "auto").startsWith("auto");
  console.info("topic model:", engine.name);
  const ask = async (system, user, schema, max_tokens) => {
    for (const temperature of [0.2, 0]) {
      const onGPU = engine.name.startsWith("GPU");
      try {
        const answer = engine.ask(system, user, schema, max_tokens, temperature);
        return await (onGPU && auto ? withLimit(answer, GPU_CALL_LIMIT_MS) : answer);
      } catch (e) {
        if (onGPU && (auto ? gpuBroken(e) : gpuLost(e))) {
          // finish on the CPU: the tree so far is kept, only this minute is asked again
          if (!auto) throw new Error("The GPU stopped responding while running the topic model. Try again with + New → Advanced → Topic model: Automatic or CPU.");
          console.warn("GPU topic model misbehaved, switching to the CPU:", e?.message || e);
          self.postMessage({ type: "gpu-bad", id: gpu?.id });
          engine.close(); // may never settle on a hung GPU: don't wait for it
          post("model", 0, "the GPU can't run the topic model here, continuing on the CPU");
          engine = await cpuEngine("light");
          console.info("topic model:", engine.name);
          return ask(system, user, schema, max_tokens);
        }
        console.warn("topic model call failed, " + (temperature ? "retrying" : "skipping this minute") + ":", e?.message || e);
      }
    }
    return {}; // applyMoves treats an empty answer as "same topic continues"
  };
  const tree = new C.Tree(), wins = C.windows(utts, o.window), digest = [], t0 = Date.now();
  let prevTail = [], mentions = 0;
  for (let i = 0; i < wins.length; i++) {
    const res = await ask(prompts.topics.system, C.topicsPrompt(tree, wins[i], prevTail, speakerMap), prompts.topics.schema, 700);
    C.applyMoves(tree, wins[i], res);
    const d = C.digestEntry(tree, wins[i], res, mentions);
    mentions += d.side.length;
    digest.push(d);
    prevTail = wins[i].slice(-4);
    post("topics", (i + 1) / wins.length, `minute ${i + 1} of ${wins.length} · ${tree.order.length} topics · ${engine.name.split(" · ")[0]}${eta(t0, (i + 1) / wins.length)}`);
  }
  await engine.close();
  return { events: tree.events, engine: engine.name };
}

self.onmessage = async ({ data }) => {
  const { audio, opts } = data;
  try {
    const o = {
      whisper: "onnx-community/whisper-base.en_timestamped",
      llm: "auto",
      language: "en",
      window: 60,
      ...opts,
    };
    // No usable GPU: everything runs on the CPU (slower, but it works anywhere)
    const gpu = await realGPU();
    post("transcribe", 0, gpu ? "loading Whisper" : "loading Whisper (no usable GPU: running on the CPU)");
    const transcript = await transcribe(audio, o, gpu);
    post("speakers", 0, "loading the voice model");
    const turns = await speakers(audio, transcript, o.speakers ?? 2, gpu);
    const utts = C.merge(transcript, turns);
    const names = (o.names || "").split(",").map((s) => s.trim()).filter(Boolean);
    const speakerMap = C.speakerNames(utts, names);
    post("model", 0, "loading the topic model");
    const { events, engine } = await topics(utts, speakerMap, o, gpu);
    const log = C.eventLog(o.title || "conversation", utts, events, speakerMap);
    log.meta.source = { file: o.filename, start: o.start || 0, duration: o.duration || null, processed: "browser", gpu: gpu?.id || null, topic_model: engine };
    self.postMessage({ type: "done", log });
  } catch (err) {
    self.postMessage({ type: "error", message: err?.message || String(err) });
  }
};
