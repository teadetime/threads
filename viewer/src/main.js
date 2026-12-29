import { buildModel } from "./model.js";
import { LAYOUTS } from "./layouts.js";
import { Viewer, nodeColor, fmtTime } from "./scene.js";
// Conversation files can come from anyone: never let their text become markup.
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
import { server, detectServer, serverJobs, serverResult, serverDelete, serverPatch, serverUpload, serverSaveResult, local, devFiles, demoFiles } from "./library.js";

const $ = (s) => document.querySelector(s);

// ---------------------------------------------------------------------------
// Settings (persisted locally)
// ---------------------------------------------------------------------------
const DEFAULTS = {
  layout: "river", colorBy: "thread", labels: "all", trail: "recent",
  routed: true, ghost: false, assoc: true, follow: false, flat: false, flow: "lr",
  step: 1, spread: 1, dotSize: 0.28, branchWidth: 2.5, trailWidth: 4, trailLength: 60, transition: 6, bloom: 0.9,
};
const STORE = "threads.settings.v2";
const S = { ...DEFAULTS, ...JSON.parse(localStorage.getItem(STORE) || "{}") };
if (!LAYOUTS[S.layout]) S.layout = DEFAULTS.layout;
const save = () => localStorage.setItem(STORE, JSON.stringify(S));
// URL hash overrides for bookmarking a view, e.g. #layout=canopy&t=400&data=catchup
const HASH = new URLSearchParams(location.hash.slice(1));
if (LAYOUTS[HASH.get("layout")]) S.layout = HASH.get("layout");
for (const [k, v] of HASH) if (k in DEFAULTS && k !== "layout") S[k] = typeof DEFAULTS[k] === "number" ? +v : typeof DEFAULTS[k] === "boolean" ? v === "1" : v;

const CONTROLS = [
  { k: "colorBy", label: "color by", type: "select", options: { thread: "train of thought", branch: "top-level topic", speaker: "who raised it" } },
  { k: "labels", label: "labels", type: "select", options: { all: "all", smart: "smart", none: "none" } },
  { k: "trail", label: "orb trail", type: "select", options: { recent: "recent (comet)", full: "full walk", off: "off" } },
  { k: "routed", label: "walk the branches", type: "check" },
  { k: "ghost", label: "show future", type: "check" },
  { k: "assoc", label: "associations", type: "check" },
  { k: "follow", label: "follow orb", type: "check" },
  { k: "flat", label: "river: flat 2D", type: "check", reframe: true },
  { k: "flow", label: "river: direction", type: "select", reframe: true,
    options: { lr: "left → right", tb: "top → bottom", bt: "bottom → top", rl: "right → left" } },
  { k: "step", label: "dot spacing", type: "range", min: 0.4, max: 2.5, step: 0.05 },
  { k: "spread", label: "branch spread", type: "range", min: 0.3, max: 2.5, step: 0.05 },
  { k: "dotSize", label: "dot size", type: "range", min: 0.08, max: 0.8, step: 0.02 },
  { k: "branchWidth", label: "branch width", type: "range", min: 0.5, max: 6, step: 0.25 },
  { k: "trailLength", label: "trail length (s)", type: "range", min: 5, max: 300, step: 5 },
  { k: "trailWidth", label: "trail width", type: "range", min: 1, max: 10, step: 0.5 },
  { k: "transition", label: "jump time (s)", type: "range", min: 0.5, max: 20, step: 0.5 },
  { k: "bloom", label: "glow", type: "range", min: 0, max: 2.5, step: 0.05 },
];

const viewer = new Viewer($("#stage"));
let model = null;
let playing = false;
let t = 0;

function rebuild(opts = {}) {
  if (!model) return;
  viewer.set(model, S.layout, { ...S }, opts);
  viewer.setTime(t);
  drawTimeline();
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------
const layoutBar = $("#layouts");
Object.entries(LAYOUTS).forEach(([key, L], i) => {
  const b = document.createElement("button");
  b.textContent = `${i + 1} ${L.name}`;
  b.dataset.key = key;
  b.onclick = () => setLayout(key);
  layoutBar.appendChild(b);
});
function setLayout(key) {
  S.layout = key; save();
  for (const b of layoutBar.children) b.classList.toggle("on", b.dataset.key === key);
  $("#blurb").textContent = LAYOUTS[key].blurb;
  rebuild({ resetCamera: true });
}

const ctlRoot = $("#controls");
const ctlEls = {};
for (const c of CONTROLS) {
  const row = document.createElement("div");
  row.className = "ctl" + (c.type === "check" ? " check" : "");
  const lab = document.createElement("label");
  lab.textContent = c.label;
  row.appendChild(lab);
  let input;
  if (c.type === "select") {
    input = document.createElement("select");
    for (const [v, txt] of Object.entries(c.options)) input.add(new Option(txt, v));
    input.value = S[c.k];
    input.onchange = () => { S[c.k] = input.value; save(); rebuild({ resetCamera: !!c.reframe }); };
  } else if (c.type === "check") {
    input = document.createElement("input");
    input.type = "checkbox";
    input.checked = S[c.k];
    input.onchange = () => { S[c.k] = input.checked; save(); rebuild({ resetCamera: !!c.reframe }); };
  } else {
    input = document.createElement("input");
    Object.assign(input, { type: "range", min: c.min, max: c.max, step: c.step, value: S[c.k] });
    const val = document.createElement("span");
    val.className = "val";
    val.textContent = S[c.k];
    input.oninput = () => { S[c.k] = +input.value; val.textContent = input.value; save(); rebuild(); };
    row.append(input, val);
    ctlEls[c.k] = input;
    ctlRoot.appendChild(row);
    continue;
  }
  row.appendChild(input);
  ctlEls[c.k] = input;
  ctlRoot.appendChild(row);
}
$("#resetcam").onclick = () => viewer.resetCamera();

// ---------------------------------------------------------------------------
// Library: homelab server jobs, this browser (IndexedDB), dev files, demos.
// ---------------------------------------------------------------------------
async function loadUrl(url) { loadLog(await (await fetch(url)).json()); }
let current = { key: "", log: null }; // the open conversation and where it lives
function loadLog(log) {
  current.log = log;
  model = buildModel(log);
  t = +(HASH.get("t") ?? 0);
  playing = false;
  $("#play").textContent = "▶";
  editingSpeakers = false;
  renderSpeakers();
  lastU = -1;
  lastNode = null;
  rebuild({ resetCamera: true });
  updateWhere();
}

// --- speaker names: rename, then save wherever the conversation lives ------------
let editingSpeakers = false;
function renderSpeakers() {
  const sp = model?.meta.speakers || [];
  $("#speakers").innerHTML = sp.map((s) => `<span style="--c:${esc(s.color)}">${esc(s.name)}</span>`).join("")
    + (sp.length && !editingSpeakers ? `<button class="rename" title="change the speakers' names">rename</button>` : "");
  const ed = $("#spkedit");
  ed.hidden = !editingSpeakers;
  if (!editingSpeakers) return;
  ed.innerHTML = sp.map((s, i) => `<label style="--c:${esc(s.color)}"><i></i><input data-i="${i}" value="${esc(s.name)}" maxlength="60" /></label>`).join("")
    + `<small>${saveNote()}</small><div class="row"><button data-act="cancel">cancel</button><button class="primary" data-act="save">save names</button></div>`;
  ed.querySelector("input")?.focus();
}
const saveNote = () => current.key.startsWith("server:") ? "saved on your server"
  : current.key.startsWith("local:") ? "saved in this browser" : "a renamed copy is saved in this browser";
$("#speakers").onclick = (e) => { if (e.target.closest(".rename")) { editingSpeakers = true; renderSpeakers(); } };
$("#spkedit").onkeydown = (e) => { if (e.key === "Enter") saveSpeakers(); if (e.key === "Escape") { editingSpeakers = false; renderSpeakers(); } };
$("#spkedit").onclick = (e) => {
  const act = e.target.dataset?.act;
  if (act === "cancel") { editingSpeakers = false; renderSpeakers(); }
  if (act === "save") saveSpeakers();
};
async function saveSpeakers() {
  const log = current.log;
  const names = [...$("#spkedit").querySelectorAll("input")].map((el) => el.value.trim());
  log.meta.speakers.forEach((s, i) => { if (names[i]) s.name = names[i]; });
  editingSpeakers = false;
  model = buildModel(log); // names feed the transcript and the speaker colours' legend
  lastU = -1;
  renderSpeakers();
  rebuild();
  try {
    const [kind, id] = [current.key.slice(0, current.key.indexOf(":")), current.key.slice(current.key.indexOf(":") + 1)];
    if (kind === "server") {
      const r = await serverPatch(id, { names: log.meta.speakers.map((s) => s.name) });
      if (!r.ok) throw new Error((await r.text().catch(() => "")) || `HTTP ${r.status}`);
    }
    else if (kind === "local") await local.update(id, log);
    else { // a demo or dev file can't be changed in place: keep a renamed copy here
      const lid = await local.put(log, log.meta?.title);
      await refreshLibrary(`local:${lid}`);
      current.key = `local:${lid}`;
      updateWhere();
    }
  } catch (err) {
    alert(`Couldn't save the names (${err.message}). Use "download" to keep a copy.`);
  }
}

// --- download the open conversation (with any renames) as a .threads.json --------
$("#dlbtn").onclick = () => {
  if (!current.log) return;
  const name = (current.log.meta?.title || "conversation").replace(/[^\w\- ]+/g, "").trim().replace(/\s+/g, "-") || "conversation";
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([JSON.stringify(current.log)], { type: "application/json" })),
    download: `${name}.threads.json`,
  });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

// --- display settings live behind the gear ----------------------------------------
function showSettings(open) {
  $("#settings").hidden = !open;
  $("#gear").setAttribute("aria-expanded", String(open));
  localStorage.setItem("threads.settingsOpen", open ? "1" : "");
}
$("#gear").onclick = () => showSettings($("#settings").hidden);
showSettings(!!localStorage.getItem("threads.settingsOpen"));

const ds = $("#dataset");
let jobs = [];
async function refreshLibrary(select) {
  const [srv, loc, dev, demo] = await Promise.all([serverJobs().catch(() => []), local.list().catch(() => []), import.meta.env.DEV ? devFiles() : [], demoFiles()]);
  jobs = srv;
  const prev = select ?? ds.value;
  ds.innerHTML = "";
  const group = (label, items) => {
    if (!items.length) return;
    const g = document.createElement("optgroup");
    g.label = label;
    for (const [value, text] of items) g.appendChild(new Option(text, value));
    ds.appendChild(g);
  };
  group("My server", srv.filter((j) => j.status === "done").map((j) => [`server:${j.id}`, j.title]));
  group("This browser", loc.map((c) => [`local:${c.id}`, c.title]));
  group("Dev files", dev.map((f) => [`url:${f}`, f.split("/").pop().replace(".threads.json", "")]));
  group("Demos", demo.map((f) => [`url:${f}`, f.split("/").pop().replace(".threads.json", "")]));
  if ([...ds.options].some((o) => o.value === prev)) ds.value = prev;
  renderJobs();
  updateWhere();
}
function updateWhere() {
  const v = ds.value || "";
  $("#where").textContent = v.startsWith("server:") ? "on my server" : v.startsWith("local:") ? "in this browser" : "";
  $("#delbtn").disabled = !(v.startsWith("server:") || v.startsWith("local:"));
  $("#upbtn").hidden = !(server.available && v.startsWith("local:"));
  $("#dlbtn").disabled = !current.log;
}
async function openSelected() {
  const v = ds.value;
  if (!v) return;
  updateWhere();
  const [kind, id] = [v.slice(0, v.indexOf(":")), v.slice(v.indexOf(":") + 1)];
  current.key = v;
  if (kind === "server") loadLog(await serverResult(id));
  else if (kind === "local") loadLog(await local.get(id));
  else loadUrl(id);
}
ds.onchange = openSelected;
// Move a conversation from this browser to the server (then it's on every device).
$("#upbtn").onclick = async () => {
  const v = ds.value;
  if (!v.startsWith("local:")) return;
  $("#upbtn").disabled = true;
  try {
    const job = await serverSaveResult(await local.get(v.slice(6)), ds.selectedOptions[0]?.text);
    await local.remove(v.slice(6));
    await refreshLibrary(`server:${job.id}`);
    openSelected();
  } catch (err) {
    alert(`Upload failed: ${err.message}`);
  } finally {
    $("#upbtn").disabled = false;
  }
};
$("#delbtn").onclick = async () => {
  const v = ds.value, label = ds.selectedOptions[0]?.text;
  if (!confirm(`Delete "${label}"? ${v.startsWith("server:") ? "This removes the recording and all results from the server." : "This removes it from this browser."}`)) return;
  if (v.startsWith("server:")) await serverDelete(v.slice(7));
  else if (v.startsWith("local:")) await local.remove(v.slice(6));
  await refreshLibrary("");
  openSelected();
};

// Jobs in progress (server) + browser processing, with live progress.
const browserJobs = new Map();
function renderJobs() {
  const active = [
    ...jobs.filter((j) => j.status !== "done").map((j) => ({ ...j, where: "my server" })),
    ...browserJobs.values(),
  ];
  $("#jobs").innerHTML = active.map((j) => `
    <div class="job ${j.status === "error" ? "error" : ""}" data-id="${esc(j.id)}" data-where="${esc(j.where)}">
      <div class="t"><b>${esc(j.title)}</b><span>${esc(j.where)} · ${esc(j.status === "queued" ? "queued" : j.status === "error" ? "failed" : j.stage)}</span></div>
      <div class="bar"><i style="width:${(100 * (j.status === "error" ? 1 : j.progress || 0)).toFixed(1)}%"></i></div>
      <div class="m">${esc(j.status === "error" ? j.error : j.message || "")}${j.status === "error" && j.where === "my server" ? ` · <a href="#" data-del="${esc(j.id)}">remove</a>` : ""}</div>
    </div>`).join("");
}
$("#jobs").onclick = async (e) => {
  const id = e.target.dataset?.del;
  if (id) { e.preventDefault(); await serverDelete(id); refreshLibrary(); }
};
let pollTimer = null;
async function poll() {
  if (!server.available) return;
  const before = new Set(jobs.filter((j) => j.status === "done").map((j) => j.id));
  jobs = await serverJobs().catch(() => jobs);
  const finished = jobs.find((j) => j.status === "done" && !before.has(j.id));
  if (finished) await refreshLibrary(`server:${finished.id}`).then(openSelected);
  else renderJobs();
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, jobs.some((j) => j.status === "running" || j.status === "queued") ? 2000 : 15000);
}

// New conversation dialog.
const dlg = $("#newdlg"), form = $("#newform");
const parseMMSS = (s) => (s ? s.split(":").reduce((a, p) => a * 60 + +p, 0) : null);
function openNew(file) {
  form.reset();
  $("#newmsg").textContent = "";
  // Processing in this browser is the default; a homelab server is an advanced
  // option, remembered once chosen.
  const srv = form.querySelector('input[value="server"]');
  const canProcess = server.available && server.info?.processing !== false;
  srv.disabled = !canProcess;
  $("#srvnote").textContent = !server.available ? "(not connected: open the viewer from your threads server to use it)"
    : canProcess ? "(connected)" : "(this server only stores results)";
  $("#tosrvrow").hidden = !server.available;
  const useServer = canProcess && localStorage.getItem("threads.where") === "server";
  (useServer ? srv : form.querySelector('input[value="browser"]')).checked = true;
  $("#advanced").open = useServer;
  const llm = localStorage.getItem("threads.llm");
  form.llm.value = [...form.llm.options].some((op) => op.value === llm) ? llm : "auto";
  if (file) {
    const dt = new DataTransfer();
    dt.items.add(file);
    form.file.files = dt.files;
    form.title.value = file.name.replace(/\.[^.]+$/, "");
  }
  dlg.showModal();
}
$("#newbtn").onclick = () => openNew();
form.onsubmit = async (e) => {
  if (e.submitter?.value !== "go") return;
  e.preventDefault();
  const file = form.file.files[0];
  if (!file) return;
  const opts = {
    title: form.title.value.trim() || file.name.replace(/\.[^.]+$/, ""),
    names: form.names.value,
    speakers: +form.speakers.value || 2,
    start: parseMMSS(form.start.value) || 0,
    duration: parseMMSS(form.duration.value),
  };
  const where = form.where.value;
  localStorage.setItem("threads.where", where);
  localStorage.setItem("threads.llm", form.llm.value);
  if (where === "browser") {
    opts.llm = form.llm.value;
    opts.saveToServer = server.available && form.tosrv.checked;
  }
  if (where === "server") {
    $("#gobtn").disabled = true;
    try {
      await serverUpload(file, opts, (f) => ($("#newmsg").textContent = `uploading… ${(100 * f).toFixed(0)}%`));
      dlg.close();
      await refreshLibrary();
      poll();
    } catch (err) {
      $("#newmsg").textContent = `Upload failed: ${err.message}`;
    } finally {
      $("#gobtn").disabled = false;
    }
  } else {
    dlg.close();
    processInBrowser(file, opts);
  }
};

async function processInBrowser(file, opts) {
  const id = crypto.randomUUID().slice(0, 8);
  const job = { id, title: opts.title, where: "this browser", status: "running", stage: "starting", progress: 0, message: "" };
  browserJobs.set(id, job);
  renderJobs();
  viewer.busy = true;
  try {
    const { runInBrowser } = await import("./browser/run.js");
    const log = await runInBrowser(file, opts, (stage, frac, message) => {
      Object.assign(job, { stage, progress: frac, message });
      renderJobs();
    });
    browserJobs.delete(id);
    let select;
    if (opts.saveToServer) {
      try {
        select = `server:${(await serverSaveResult(log, opts.title)).id}`;
      } catch (err) {
        alert(`Couldn't save to your server (${err.message}); kept it in this browser instead.`);
      }
    }
    if (!select) select = `local:${await local.put(log, opts.title)}`;
    await refreshLibrary(select);
    openSelected();
  } catch (err) {
    console.error(err);
    Object.assign(job, { status: "error", error: err.message || String(err) });
    renderJobs();
  } finally {
    viewer.busy = [...browserJobs.values()].some((j) => j.status === "running");
  }
}

// Open a file: a .threads.json is saved to this browser's library; audio opens the New dialog.
async function openFile(file) {
  if (/\.json$/i.test(file.name)) {
    const log = JSON.parse(await file.text());
    const lid = await local.put(log, log.meta?.title || file.name.replace(/\.threads\.json$|\.json$/i, ""));
    await refreshLibrary(`local:${lid}`);
    openSelected();
  } else openNew(file);
}
$("#file").onchange = (e) => e.target.files[0] && openFile(e.target.files[0]);
addEventListener("dragover", (e) => { e.preventDefault(); document.body.classList.add("dragging"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", (e) => {
  e.preventDefault();
  document.body.classList.remove("dragging");
  if (e.dataTransfer.files[0]) openFile(e.dataTransfer.files[0]);
});

detectServer().then(async () => {
  await refreshLibrary();
  if (HASH.get("data")) ds.value = [...ds.options].find((o) => o.value.endsWith(`/${HASH.get("data")}.threads.json`))?.value ?? ds.value;
  openSelected();
  poll();
});

// ---------------------------------------------------------------------------
// Timeline mini-map: one lane per train of thought over time; doubles as the scrubber
// ---------------------------------------------------------------------------
const tl = $("#timeline"), canvas = tl.querySelector("canvas"), ctx = canvas.getContext("2d");
function drawTimeline() {
  if (!model) return;
  const dpr = devicePixelRatio, w = tl.clientWidth, h = tl.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const D = model.duration;
  const nC = model.chains.length;
  const y = (id) => 4 + (model.nodes.get(id).chain / Math.max(1, nC - 1)) * (h - 8);
  const x = (tt) => (tt / D) * w;
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(148,163,184,0.25)";
  ctx.beginPath();
  model.segments.forEach((s, i) => {
    if (i) { ctx.moveTo(x(s.t0), y(model.segments[i - 1].node)); ctx.lineTo(x(s.t0), y(s.node)); }
  });
  ctx.stroke();
  ctx.lineWidth = 3;
  for (const s of model.segments) {
    ctx.strokeStyle = "#" + nodeColor(model, s.node, S.colorBy).getHexString();
    ctx.beginPath(); ctx.moveTo(x(s.t0), y(s.node)); ctx.lineTo(x(s.t1), y(s.node)); ctx.stroke();
  }
  ctx.fillStyle = "#fde68a";
  for (const a of model.assocs) ctx.fillRect(x(a.t) - 1, 0, 2, 4);
  ctx.fillStyle = "#fff";
  for (const a of model.asides) ctx.fillRect(x(a.t) - 1, h - 4, 2, 4);
}
new ResizeObserver(drawTimeline).observe(tl);
let scrubbing = false;
const scrubTo = (e) => {
  const r = tl.getBoundingClientRect();
  t = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * model.duration;
};
tl.onpointerdown = (e) => { if (!model) return; scrubbing = true; tl.setPointerCapture(e.pointerId); scrubTo(e); };
tl.onpointermove = (e) => scrubbing && scrubTo(e);
tl.onpointerup = () => (scrubbing = false);

// ---------------------------------------------------------------------------
// Playback, transcript, breadcrumb
// ---------------------------------------------------------------------------
const togglePlay = () => {
  if (model && t >= model.duration) t = 0;
  playing = !playing;
  $("#play").textContent = playing ? "❚❚" : "▶";
};
$("#play").onclick = togglePlay;
viewer.onJump = (tt) => (t = tt);

addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  const keys = Object.keys(LAYOUTS);
  if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowRight") t += 10;
  else if (e.key === "ArrowLeft") t -= 10;
  else if (e.key >= "1" && e.key <= String(keys.length)) setLayout(keys[+e.key - 1]);
  else if (e.key === "r") viewer.resetCamera();
  else if (e.key === "h") document.body.classList.toggle("bare");
  else if (e.key === "g") { S.ghost = !S.ghost; ctlEls.ghost.checked = S.ghost; save(); rebuild(); }
  else if (e.key === "f") { S.follow = !S.follow; ctlEls.follow.checked = S.follow; save(); rebuild(); }
});

let lastU = -1, lastNode = null;
function updateSide() {
  const ui = model.utteranceAt(t);
  if (fullOpen) updateFull(ui);
  else if (ui !== lastU) {
    lastU = ui;
    const from = Math.max(0, ui - 5), to = Math.min(model.utterances.length, ui + 7);
    const html = [];
    for (let i = from; i < to; i++) {
      const u = model.utterances[i], sp = model.speakers.get(u.speaker);
      const cls = i === ui ? "now" : i < ui ? "past" : "";
      html.push(`<div class="u ${cls}" data-t="${+u.t}" style="--c:${esc(sp?.color ?? "#fff")}"><span class="tag">${fmtTime(u.t)}</span><b>${esc(sp?.name ?? u.speaker)}</b>${esc(u.text)}</div>`);
    }
    $("#transcript").innerHTML = html.join("");
  }
  const node = model.segments[model.segmentAt(t)].node;
  const label = model.labelAt(node, t);
  if (node + label !== lastNode) {
    lastNode = node + label;
    $("#crumb").innerHTML = model.ancestors(node).reverse()
      .map((id) => `<span style="--c:#${nodeColor(model, id).getHexString()}">${esc(model.labelAt(id, t))}</span>`).join("<i>›</i>");
  }
}
$("#transcript").onclick = (e) => { const u = e.target.closest(".u"); if (u) t = +u.dataset.t; };

// --- full transcript: read, search and jump through the whole conversation -------
let fullOpen = localStorage.getItem("threads.fullTranscript") === "1";
let fullFor = null, fullQuery = "", fullNow = -1, userScrolled = 0;
const fullEl = $("#full");
const reEsc = (q) => q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// Escape the text, then mark the search matches (on the escaped pieces, never raw HTML).
const marked = (text, re) => (re ? String(text).split(re).map((p, i) => (i % 2 ? `<mark>${esc(p)}</mark>` : esc(p))).join("") : esc(text));
// The topic a line belongs to, as a path ("Travel › Bikes"); the root "Conversation" is left out.
const topicPath = (u) => {
  const node = model.segments[model.segmentAt(u.t)].node;
  return { node, path: model.ancestors(node).reverse().slice(1).map((id) => model.labelAt(id, u.t)) };
};
function buildFull() {
  fullFor = model;
  fullNow = -1;
  const q = fullQuery.trim();
  const re = q ? new RegExp(`(${reEsc(q)})`, "ig") : null;
  const test = q ? new RegExp(reEsc(q), "i") : null;
  const html = [];
  let lastNode = null, hits = 0;
  model.utterances.forEach((u, i) => {
    const sp = model.speakers.get(u.speaker);
    const name = sp?.name ?? u.speaker;
    if (test && !test.test(u.text) && !test.test(name)) return;
    hits++;
    const { node, path } = topicPath(u);
    if (node !== lastNode) {
      lastNode = node;
      const col = "#" + nodeColor(model, node).getHexString();
      html.push(`<div class="h" data-t="${+u.t}" style="--c:${col}">${path.length ? path.map(esc).join(" › ") : "Start"} <small>${fmtTime(u.t)}</small></div>`);
    }
    html.push(`<div class="u" data-i="${i}" data-t="${+u.t}" style="--c:${esc(sp?.color ?? "#fff")}"><span class="tag">${fmtTime(u.t)}</span><b>${marked(name, re)}</b>${marked(u.text, re)}</div>`);
  });
  fullEl.innerHTML = html.join("") || `<div class="u">nothing matches "${esc(q)}"</div>`;
  $("#fcount").textContent = q ? `${hits} line${hits === 1 ? "" : "s"} match` : `${model.utterances.length} lines · click one to jump there`;
}
function updateFull(ui) {
  if (fullFor !== model) buildFull();
  if (ui === fullNow) return;
  fullEl.querySelector(".u.now")?.classList.remove("now");
  fullNow = ui;
  const el = fullEl.querySelector(`.u[data-i="${ui}"]`);
  if (!el) return;
  el.classList.add("now");
  // Follow along, but not while someone is reading elsewhere or searching.
  if (!fullQuery.trim() && performance.now() - userScrolled > 8000) {
    fullEl.scrollTop = el.offsetTop - fullEl.clientHeight / 3;
  }
}
function showFull(open) {
  fullOpen = open;
  localStorage.setItem("threads.fullTranscript", open ? "1" : "");
  $("#side").classList.toggle("full", open);
  $("#fullwrap").hidden = !open;
  $("#fullbtn").setAttribute("aria-expanded", String(open));
  $("#fullbtn").textContent = open ? "close full transcript" : "full transcript";
  lastU = -1;
  fullFor = null;
  userScrolled = 0;
}
$("#fullbtn").onclick = () => showFull(!fullOpen);
for (const ev of ["wheel", "touchmove", "keydown", "mousedown"]) fullEl.addEventListener(ev, () => (userScrolled = performance.now()), { passive: true });
fullEl.onclick = (e) => {
  const el = e.target.closest(".u[data-t], .h");
  if (!el) return;
  t = +el.dataset.t;
  userScrolled = performance.now(); // stay where they clicked
};
let searchTimer = null;
$("#fsearch").oninput = (e) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { fullQuery = e.target.value; fullFor = null; fullEl.scrollTop = 0; }, 150);
};
$("#fsearch").onkeydown = (e) => { if (e.key === "Escape") { e.target.value = ""; fullQuery = ""; fullFor = null; } };
// The whole transcript as plain text, with a heading wherever the topic changes.
$("#ftxt").onclick = () => {
  if (!model) return;
  const title = model.meta?.title || "conversation";
  const out = [title, "=".repeat(title.length), ""];
  let lastNode = null;
  for (const u of model.utterances) {
    const { node, path } = topicPath(u);
    if (node !== lastNode) {
      lastNode = node;
      out.push("", `## ${path.join(" > ") || "Start"}  [${fmtTime(u.t)}]`, "");
    }
    out.push(`[${fmtTime(u.t)}] ${model.speakers.get(u.speaker)?.name ?? u.speaker}: ${u.text}`);
  }
  const name = title.replace(/[^\w\- ]+/g, "").trim().replace(/\s+/g, "-") || "conversation";
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([out.join("\n") + "\n"], { type: "text/plain;charset=utf-8" })),
    download: `${name}.transcript.txt`,
  });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
showFull(fullOpen);

let prev = performance.now();
function tick(now) {
  const dt = (now - prev) / 1000;
  prev = now;
  if (model) {
    if (playing && !scrubbing) {
      t += dt * +$("#speed").value;
      if (t >= model.duration) { t = model.duration; playing = false; $("#play").textContent = "▶"; }
    }
    t = Math.min(Math.max(0, t), model.duration);
    viewer.setTime(t);
    $("#playhead").style.left = `${(t / model.duration) * 100}%`;
    $("#clock").textContent = `${fmtTime(t)} / ${fmtTime(model.duration)}`;
    updateSide();
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
setLayout(S.layout);
