// Where conversations come from:
//   server  - the homelab server this page is served from (/api), if any
//   local   - saved in this browser (IndexedDB); never leaves the device
//   dev     - viewer/public/data/private (written by `threads process --viewer`)
//   demo    - the fake logs

export const server = { available: false, info: null };

export async function detectServer() {
  try {
    const r = await fetch("api/info");
    if (r.ok) {
      server.info = await r.json();
      server.available = !!server.info.server;
    }
  } catch {
    server.available = false;
  }
  return server.available;
}

// --- server ----------------------------------------------------------------
export const serverJobs = async () => (server.available ? (await fetch("api/jobs")).json() : []);
export const serverResult = async (id) => (await fetch(`api/jobs/${id}/result`)).json();
export const serverDelete = (id) => fetch(`api/jobs/${id}`, { method: "DELETE" });
export const serverPatch = (id, body) =>
  fetch(`api/jobs/${id}`, { method: "PATCH", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

export function serverUpload(file, fields, onProgress) {
  return new Promise((resolve, reject) => {
    const fd = new FormData();
    fd.append("file", file);
    for (const [k, v] of Object.entries(fields)) if (v !== undefined && v !== null && v !== "") fd.append(k, v);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "api/jobs");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    xhr.onload = () => (xhr.status < 300 ? resolve(JSON.parse(xhr.responseText)) : reject(new Error(xhr.responseText || xhr.status)));
    xhr.onerror = () => reject(new Error("upload failed"));
    xhr.send(fd);
  });
}

// A finished conversation (processed in this browser) to the server's library.
// Only the result is sent: transcript, speakers, topics; never the audio.
export async function serverSaveResult(log, title) {
  const r = await fetch(`api/conversations${title ? `?title=${encodeURIComponent(title)}` : ""}`, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(log),
  });
  if (!r.ok) throw new Error((await r.text().catch(() => "")) || `HTTP ${r.status}`);
  return r.json();
}

// --- this browser (IndexedDB) ---------------------------------------------------
let dbp;
const db = () =>
  (dbp ??= new Promise((resolve, reject) => {
    const req = indexedDB.open("threads", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("conversations", { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  }));
const tx = async (mode, fn) => {
  const store = (await db()).transaction("conversations", mode).objectStore("conversations");
  return new Promise((resolve, reject) => {
    const req = fn(store);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
};
export const local = {
  list: async () => (await tx("readonly", (s) => s.getAll())).map(({ id, title, created }) => ({ id, title, created })).sort((a, b) => b.created - a.created),
  get: async (id) => (await tx("readonly", (s) => s.get(id)))?.log,
  put: (log, title) => {
    const id = crypto.randomUUID().slice(0, 12);
    return tx("readwrite", (s) => s.put({ id, title: title || log.meta?.title || "conversation", created: Date.now(), log })).then(() => id);
  },
  update: async (id, log) => {
    const rec = await tx("readonly", (s) => s.get(id));
    if (!rec) throw new Error("not in this browser any more");
    return tx("readwrite", (s) => s.put({ ...rec, log, title: log.meta?.title || rec.title }));
  },
  remove: (id) => tx("readwrite", (s) => s.delete(id)),
};

// --- dev files + demos ------------------------------------------------------------
const listing = (dir) =>
  fetch(`${dir}/index.json`).then((r) => (r.ok ? r.json() : [])).catch(() => []).then((fs) => fs.map((f) => `${dir}/${f}`));
export const devFiles = () => listing("data/private");
export const demoFiles = () => listing("data");
