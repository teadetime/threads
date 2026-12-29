// In-browser processing, main-thread side: decode the recording with the
// browser's own decoders (WebCodecs, via Mediabunny for the container formats),
// then hand 16 kHz mono samples to the worker. Streams the file: a 3 h
// recording never sits in memory at its original sample rate.

import { Input, BlobSource, ALL_FORMATS, AudioSampleSink } from "mediabunny";

const SR = 16000;

// Resample one block of mono audio to 16 kHz with the browser's resampler.
async function resample(mono, rate, outLength) {
  if (rate === SR) return mono.subarray(0, outLength);
  const ctx = new OfflineAudioContext(1, outLength, SR);
  const buf = ctx.createBuffer(1, mono.length, rate);
  buf.copyToChannel(mono, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  src.start();
  return (await ctx.startRendering()).getChannelData(0);
}

export async function decode(file, start = 0, duration = null, onProgress = () => {}) {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  try {
    const track = await input.getPrimaryAudioTrack().catch(() => null);
    if (!track) throw new Error(`Couldn't find any audio in "${file.name}". Try an mp3, m4a, wav, ogg/opus, flac, webm or mp4 file.`);
    if (!(await track.canDecode())) throw new Error(`This browser can't decode the audio in "${file.name}" (${track.codec || "unknown codec"}). Try converting it to mp3 or m4a.`);
    const total = await input.computeDuration();
    const t0 = Math.max(0, start || 0), t1 = Math.min(total, duration ? t0 + duration : total);
    if (!(t1 > t0)) throw new Error("The chosen start is past the end of the recording.");

    const out = new Float32Array(Math.ceil((t1 - t0) * SR) + SR);
    let written = 0, rate = 0, block = null, filled = 0, plane = null;
    const flush = async (n, outN) => {
      const r = await resample(block.subarray(0, n), rate, outN);
      out.set(r.subarray(0, Math.min(r.length, out.length - written)), written);
      written += Math.min(r.length, out.length - written);
    };
    for await (const sample of new AudioSampleSink(track).samples(t0, t1)) {
      try {
        if (!rate) { rate = sample.sampleRate; block = new Float32Array(rate * 30); }
        const n = sample.numberOfFrames, ch = sample.numberOfChannels;
        // frames before t0 / after t1 (the first and last packets overhang the slice)
        const skip = Math.max(0, Math.round((t0 - sample.timestamp) * rate));
        const keep = Math.min(n, Math.round((t1 - sample.timestamp) * rate)) - skip;
        if (keep <= 0) continue;
        if (!plane || plane.length < n) plane = new Float32Array(n);
        const mono = new Float32Array(keep);
        for (let c = 0; c < ch; c++) {
          sample.copyTo(plane, { planeIndex: c, format: "f32-planar" });
          for (let i = 0; i < keep; i++) mono[i] += plane[skip + i] / ch;
        }
        // exact 30 s blocks -> exactly 30 s of 16 kHz output each, so no drift
        for (let i = 0; i < keep; ) {
          const take = Math.min(keep - i, block.length - filled);
          block.set(mono.subarray(i, i + take), filled);
          filled += take; i += take;
          if (filled === block.length) { await flush(filled, SR * 30); filled = 0; }
        }
        onProgress(Math.min(1, (sample.timestamp + n / rate - t0) / (t1 - t0)));
      } finally {
        sample.close();
      }
    }
    if (filled) await flush(filled, Math.round((filled / rate) * SR));
    if (!written) throw new Error(`No audio could be decoded from "${file.name}".`);
    return out.slice(0, written);
  } finally {
    input.dispose?.();
  }
}

// GPUs that failed the topic model here: "auto" goes straight to the CPU next time.
const BAD = "threads.badGPUs";
const badGPUs = () => { try { return JSON.parse(localStorage.getItem(BAD)) || []; } catch { return []; } };
function rememberBadGPU(id) {
  if (id && !badGPUs().includes(id)) localStorage.setItem(BAD, JSON.stringify([...badGPUs(), id]));
}

export async function runInBrowser(file, opts, progress) {
  // The models (~2.7 GB) are cached per site; ask the browser not to evict
  // them under storage pressure so the download happens once.
  await navigator.storage?.persist?.().catch(() => {});
  progress("decode", 0, "reading the recording");
  const audio = await decode(file, opts.start, opts.duration, (f) => progress("decode", f, "decoding audio"));
  progress("decode", 1, `${(audio.length / 16000 / 60).toFixed(1)} min of audio`);
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === "progress") progress(data.stage, data.frac, data.message);
      else if (data.type === "gpu-bad") rememberBadGPU(data.id);
      else if (data.type === "done") { worker.terminate(); resolve(data.log); }
      else if (data.type === "error") { worker.terminate(); reject(new Error(data.message)); }
    };
    worker.onerror = (e) => { worker.terminate(); reject(new Error(e.message || "worker crashed")); };
    worker.postMessage({ audio, opts: { ...opts, filename: file.name, gpuBad: badGPUs() } }, [audio.buffer]);
  });
}
