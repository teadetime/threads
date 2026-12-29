// Pure-JS port of the Python pipeline logic (threads_pipeline/speech.py, topics.py,
// consolidate.py). No browser APIs here, so it runs in a worker and in Node tests.
// Prompts + schemas are shared with Python via prompts.json.

export const fmt = (t) => {
  t = Math.floor(t);
  const h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60, s = t % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}` : `${m}:${String(s).padStart(2, "0")}`;
};

// ---------------------------------------------------------------------------
// Speakers (fast mode): pieces of speech between pauses -> embeddings -> k-means
// ---------------------------------------------------------------------------
export function pieces(transcript, { maxLen = 6, gap = 0.35 } = {}) {
  const words = transcript.flatMap((s) => s.words);
  const out = [];
  let cur = null;
  for (const w of words) {
    if (cur && (w.start - cur[1] > gap || w.end - cur[0] > maxLen)) { out.push(cur); cur = null; }
    cur = cur ? [cur[0], w.end] : [w.start, w.end];
  }
  if (cur) out.push(cur);
  return out.filter(([a, b]) => b - a >= 0.3);
}

// Seeded RNG so results are reproducible.
function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const normalize = (v) => { const n = Math.hypot(...v) + 1e-9; return v.map((x) => x / n); };

export function kmeansCos(X, w, k, { restarts = 8, iters = 50, seed = 0 } = {}) {
  const rnd = mulberry32(seed + 1);
  const pick = (p) => { const tot = p.reduce((a, b) => a + b, 0); let r = rnd() * tot; for (let i = 0; i < p.length; i++) if ((r -= p[i]) <= 0) return i; return p.length - 1; };
  let best = null, bestScore = -Infinity;
  for (let r = 0; r < restarts; r++) {
    let C = [X[pick(w)]];
    while (C.length < k) {
      const p = X.map((x, i) => (1 - Math.max(...C.map((c) => dot(x, c)))) ** 2 * w[i]);
      C.push(X[p.some((v) => v > 0) ? pick(p) : Math.floor(rnd() * X.length)]);
    }
    let lab = [];
    for (let it = 0; it < iters; it++) {
      lab = X.map((x) => { let bi = 0, bv = -Infinity; C.forEach((c, j) => { const v = dot(x, c); if (v > bv) { bv = v; bi = j; } }); return bi; });
      const N = C.map((c, j) => {
        const acc = new Array(X[0].length).fill(0);
        let any = false;
        X.forEach((x, i) => { if (lab[i] === j) { any = true; for (let d = 0; d < acc.length; d++) acc[d] += x[d] * w[i]; } });
        return any ? normalize(acc) : c;
      });
      const moved = N.some((c, j) => c.some((v, d) => Math.abs(v - C[j][d]) > 1e-6));
      C = N;
      if (!moved) break;
    }
    const score = X.reduce((s, x, i) => s + Math.max(...C.map((c) => dot(x, c))) * w[i], 0);
    if (score > bestScore) { bestScore = score; best = lab; }
  }
  return best;
}

export function labelPieces(ps, embeddings, k) {
  const X = embeddings.map((e) => normalize(Array.from(e)));
  const w = ps.map(([a, b]) => b - a);
  const lab = kmeansCos(X, w, Math.max(1, k));
  for (let i = 1; i < lab.length - 1; i++) if (lab[i - 1] === lab[i + 1] && lab[i] !== lab[i - 1] && w[i] < 1) lab[i] = lab[i - 1];
  return ps.map(([a, b], i) => ({ start: a, end: b, speaker: `s${lab[i]}` }));
}

// Words + speaker turns -> utterances (same rules as speech.merge).
export function merge(transcript, turns, maxLen = 30) {
  const words = transcript.flatMap((s) => s.words.map((w) => ({ ...w })));
  let j = 0, prev = turns[0]?.speaker ?? "s0";
  for (const w of words) {
    while (j < turns.length - 1 && turns[j].end < w.start - 5) j++;
    let best = null, overlap = 0;
    for (const t of turns.slice(j, j + 6)) {
      const o = Math.min(w.end, t.end) - Math.max(w.start, t.start);
      if (o > overlap) { best = t.speaker; overlap = o; }
    }
    if (best === null && turns.length) {
      let k = 0;
      turns.forEach((t, i) => { if (Math.abs(t.start - w.start) < Math.abs(turns[k].start - w.start)) k = i; });
      if (Math.abs(turns[k].start - w.start) < 1) best = turns[k].speaker;
    }
    w.speaker = best ?? prev;
    prev = w.speaker;
  }
  const utts = [];
  for (const w of words) {
    const u = utts[utts.length - 1];
    const gap = u ? w.start - u.t_end : 0;
    const tooLong = u && w.end - u.t > maxLen && /[.?!]\s*$/.test(u.text);
    if (!u || w.speaker !== u.speaker || gap > 2 || tooLong) utts.push({ t: w.start, t_end: w.end, speaker: w.speaker, text: w.word.trim() });
    else { u.text += w.word; u.t_end = w.end; }
  }
  return utts.map((u) => ({ ...u, t: +u.t.toFixed(2), t_end: +u.t_end.toFixed(2), text: u.text.trim() }));
}

// ---------------------------------------------------------------------------
// Topic tracking (topics.py)
// ---------------------------------------------------------------------------
export function windows(utts, seconds) {
  const out = [];
  let cur = [];
  for (const u of utts) {
    if (cur.length && u.t_end - cur[0].t > seconds && cur.length >= 3) { out.push(cur); cur = []; }
    cur.push(u);
  }
  if (cur.length) out.push(cur);
  return out;
}

export class Tree {
  constructor() {
    this.nodes = {};
    this.order = [];
    this.current = "t0";
    this.events = [];
    this._add("t0", null, "Conversation", 0, 0, null, null);
    this.visit("t0", 0);
  }
  _add(id, parent, label, spec, t, rel, by) {
    this.nodes[id] = { id, parent, label, children: [], last: t, created: t };
    this.order.push(id);
    if (parent) this.nodes[parent].children.push(id);
    this.events.push({ t, type: "node_create", id, parent, rel, label, specificity: +spec.toFixed(2), by, summary: "" });
  }
  new(parent, label, spec, t, rel, by) {
    const id = `t${this.order.length}`;
    this._add(id, parent, label, spec, t, rel, by);
    this.visit(id, t);
    return id;
  }
  visit(id, t) {
    this.current = id;
    this.nodes[id].last = t;
    this.events.push({ t, type: "visit", node: id });
  }
  render() {
    const lines = [];
    const walk = (id, depth) => {
      const n = this.nodes[id];
      lines.push(`${"  ".repeat(depth)}- ${id} ${n.label} (last ${fmt(n.last)})${id === this.current ? " ►" : ""}`);
      for (const c of n.children) walk(c, depth + 1);
    };
    walk("t0", 0);
    return lines.join("\n");
  }
}

export function topicsPrompt(tree, win, prevTail, speakers) {
  const who = Object.keys(speakers).length <= 1 ? () => "" : (u) => `${speakers[u.speaker] ?? u.speaker}: `;
  const ctx = prevTail.map((u) => `${who(u)}${u.text}`).join("\n") || "(start of conversation)";
  const chunk = win.map((u, i) => `[${i}] ${who(u)}${u.text}`).join("\n");
  let user = `Topic tree (► = current):\n${tree.render()}\n\nJust before this chunk:\n${ctx}\n\nChunk (${fmt(win[0].t)}-${fmt(win[win.length - 1].t_end)}):\n${chunk}`;
  if (tree.order.length === 1) user += '\n\nThe tree is empty: start with a "new" topic under t0 at line 0.';
  return user;
}

const clampLine = (m, win) => Math.min(Math.max(parseInt(m.line ?? 0, 10) || 0, 0), win.length - 1);

export function applyMoves(tree, win, res) {
  const log = [];
  const nonEmpty = (s) => typeof s === "string" && s.trim();
  if (res.fits_current === false && !(res.moves || []).length && nonEmpty(res.about)) {
    res.moves = [{ line: 0, op: "new", parent: tree.nodes[tree.current].parent || "t0", rel: "lateral", label: res.about.trim().slice(0, 60), specificity: 0.5 }];
    log.push("fallback: drift without a move");
  }
  const moves = (res.moves || []).filter((m) => m && typeof m === "object").sort((a, b) => (a.line || 0) - (b.line || 0));
  for (const m of moves) {
    const u = win[clampLine(m, win)];
    if (m.op === "new" && nonEmpty(m.label)) {
      const parent = tree.nodes[m.parent] ? m.parent : tree.current;
      const spec = Math.min(Math.max(+m.specificity || 0.5, 0), 1);
      const rel = m.rel === "lateral" || m.rel === "deepen" ? m.rel : "deepen";
      const id = tree.new(parent, m.label.trim(), spec, u.t, rel, u.speaker);
      for (const r of (m.related || []).slice(0, 2)) if (tree.nodes[r] && r !== id && r !== parent) tree.events.push({ t: u.t, type: "assoc", a: id, b: r, weight: 0.6, why: "" });
      log.push(`new ${id} '${m.label}' under ${parent} (${rel})`);
    } else if (m.op === "return" && tree.nodes[m.target] && m.target !== tree.current) {
      tree.visit(m.target, u.t);
      log.push(`return ${m.target}`);
    } else if (m.op === "aside" && nonEmpty(m.label)) {
      tree.events.push({ t: u.t, type: "aside", node: tree.current, label: m.label.trim() });
      log.push(`aside '${m.label}'`);
    } else log.push(`skipped ${JSON.stringify(m)}`);
  }
  for (const r of res.renames || []) {
    if (r && tree.nodes[r.id] && r.id !== "t0" && nonEmpty(r.label) && r.label.trim() !== tree.nodes[r.id].label) {
      tree.nodes[r.id].label = r.label.trim();
      tree.events.push({ t: win[win.length - 1].t, type: "relabel", node: r.id, label: r.label.trim() });
      log.push(`rename ${r.id} -> '${r.label}'`);
    }
  }
  tree.nodes[tree.current].last = win[win.length - 1].t_end;
  return log;
}

export function digestEntry(tree, win, res, mentionCount) {
  const side = [];
  for (const m of res.side || []) {
    if (m && typeof m.what === "string" && m.what.trim()) {
      const u = win[clampLine(m, win)];
      side.push({ id: `m${mentionCount + side.length}`, what: m.what.trim(), t: u.t, t_end: u.t_end, speaker: u.speaker });
    }
  }
  return { t: win[0].t, t_end: win[win.length - 1].t_end, about: (res.about || "").trim(), topic: tree.current, side };
}

// ---------------------------------------------------------------------------
// Second pass (consolidate.py)
// ---------------------------------------------------------------------------
const nodesOf = (events) => Object.fromEntries(events.filter((e) => e.type === "node_create").map((e) => [e.id, e]));
const activeAt = (events, t) => { let cur = "t0"; for (const e of events) if (e.type === "visit" && e.t <= t) cur = e.node; return cur; };
const ancestorsOf = (nodes, id) => { const out = []; while (id) { out.push(id); id = nodes[id].parent; } return out; };
const sortEvents = (ev) => ev.sort((a, b) => a.t - b.t || (a.type !== "node_create") - (b.type !== "node_create") || (a.type !== "visit") - (b.type !== "visit"));

export function renderDigest(events, digest, speakers) {
  const nodes = Object.values(nodesOf(events)).sort((a, b) => a.t - b.t);
  const topics = nodes.map((n) => `- ${n.id} '${n.label}' parent=${n.parent || "-"} started ${fmt(n.t)}`).join("\n");
  const lines = [];
  for (const d of digest) {
    lines.push(`${fmt(d.t)} [${d.topic}] ${d.about}`);
    for (const m of d.side) lines.push(`    side ${m.id} @${fmt(m.t)} (${speakers[m.speaker] ?? m.speaker}): ${m.what}`);
  }
  return `Topics:\n${topics}\n\nMinute by minute:\n${lines.join("\n")}`;
}

export function applyThemes(events, mentions, themes, { hopMin = 8, mergeGap = 30 } = {}) {
  events = events.map((e) => ({ ...e }));
  const log = [], claimed = new Set(), used = new Set();
  for (const th of themes || []) {
    const nodes = nodesOf(events);
    const label = (th.label || "").trim();
    if (!label) continue;
    const members = [...new Set(th.members || [])].filter((m) => nodes[m] && m !== "t0" && !claimed.has(m));
    const ms = [...new Set(th.mentions || [])].filter((m) => mentions[m] && !used.has(m)).map((m) => mentions[m]).sort((a, b) => a.t - b.t);
    if (members.length + ms.length < 2) { log.push(`skip '${label}': fewer than 2 pieces`); continue; }
    let parent = nodes[th.parent] ? th.parent : "t0";
    if (members.some((m) => ancestorsOf(nodes, parent).includes(m))) parent = "t0";
    const tNew = Math.min(...members.map((m) => nodes[m].t), ...ms.map((m) => m.t)) - 0.01;
    while (nodes[parent].t > tNew && parent !== "t0") parent = nodes[parent].parent;
    const nid = `c${Object.keys(nodes).filter((i) => i.startsWith("c")).length}`;
    events.push({ t: tNew, type: "node_create", id: nid, parent, rel: ms.length ? "lateral" : "deepen", label, specificity: 0.4, by: null, summary: th.why || "" });
    for (const e of events) if (e.type === "node_create" && members.includes(e.id)) { e.parent = nid; e.rel = "deepen"; }
    members.forEach((m) => claimed.add(m));
    ms.forEach((m) => used.add(m.id));
    const spans = [];
    for (const m of ms) {
      const a = m.t, b = Math.max(m.t_end, m.t + hopMin);
      if (spans.length && a - spans[spans.length - 1][1] < mergeGap) spans[spans.length - 1][1] = Math.max(spans[spans.length - 1][1], b);
      else spans.push([a, b]);
    }
    sortEvents(events);
    let hops = 0;
    for (const [a, b] of spans) {
      if (members.includes(activeAt(events, a + 0.01))) continue;
      const back = activeAt(events, b);
      events.push({ t: a, type: "visit", node: nid });
      if (back !== nid) events.push({ t: b, type: "visit", node: back });
      sortEvents(events);
      hops++;
    }
    log.push(`theme ${nid} '${label}' under ${parent}: members ${JSON.stringify(members)}, mentions ${JSON.stringify(ms.map((m) => m.what))} -> ${hops} hop(s)`);
  }
  return { events, log };
}

export const COLORS = ["#7dd3fc", "#fca5a5", "#86efac", "#c4b5fd", "#fde68a", "#f9a8d4"];

export function eventLog(title, utts, topicEvents, speakers) {
  const duration = utts.reduce((m, u) => Math.max(m, u.t_end), 0);
  const events = [...topicEvents, ...utts.map((u) => ({ t: u.t, type: "utterance", speaker: u.speaker, text: u.text, t_end: u.t_end }))];
  sortEvents(events);
  return {
    version: 1,
    meta: { title, duration, speakers: Object.entries(speakers).map(([id, name], i) => ({ id, name, color: COLORS[i % COLORS.length] })) },
    events,
  };
}

export function speakerNames(utts, names) {
  const talk = {};
  for (const u of utts) talk[u.speaker] = (talk[u.speaker] || 0) + u.t_end - u.t;
  const ids = Object.keys(talk).sort((a, b) => talk[b] - talk[a]);
  return Object.fromEntries(ids.map((s, i) => [s, names[i] || `Speaker ${String.fromCharCode(65 + i)}`]));
}
