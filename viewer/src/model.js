// Folds a .threads.json event log into something layouts can draw.
//
// Two structures, kept separate on purpose:
//   - the topic tree   (nodes, parent = "what we were on when this came up")
//   - the path         (time-ordered visits: the single conversation thread)

export function buildModel(log) {
  const nodes = new Map();
  const segments = []; // { node, t0, t1 }
  const utterances = [];
  const asides = [];
  const assocs = [];
  const duration = log.meta.duration ?? Math.max(...log.events.map((e) => e.t_end ?? e.t));

  for (const e of log.events) {
    switch (e.type) {
      case "node_create":
        nodes.set(e.id, {
          id: e.id,
          parent: e.parent,
          rel: e.rel ?? null, // "deepen" | "lateral" (LLM's DEEPEN / LATERAL op)
          children: [],
          labels: [{ t: e.t, label: e.label }],
          summary: e.summary ?? "",
          specificity: e.specificity ?? 0.5,
          by: e.by,
          created: e.t,
          visits: [],
        });
        break;
      case "visit": {
        const last = segments[segments.length - 1];
        if (last && last.node === e.node) break;
        if (last) last.t1 = e.t;
        segments.push({ node: e.node, t0: e.t, t1: duration });
        break;
      }
      case "relabel":
        nodes.get(e.node)?.labels.push({ t: e.t, label: e.label });
        break;
      case "utterance":
        utterances.push(e);
        break;
      case "aside":
        asides.push(e);
        break;
      case "assoc":
        assocs.push(e);
        break;
    }
  }
  // Drop zero-length segments (two visits at the same instant).
  for (let i = segments.length - 1; i >= 0; i--) if (segments[i].t1 - segments[i].t0 < 1e-6) segments.splice(i, 1);

  let root = null;
  for (const n of nodes.values()) {
    if (n.parent && nodes.has(n.parent)) nodes.get(n.parent).children.push(n.id);
    else root = root ?? n.id;
  }
  segments.forEach((s, i) => nodes.get(s.node).visits.push({ t0: s.t0, t1: s.t1, seg: i }));

  // Depth, max depth, DFS order, top-level branch (for color), subtree weight.
  let maxDepth = 0;
  const dfsOrder = [];
  const walk = (id, depth, branch) => {
    const n = nodes.get(id);
    n.depth = depth;
    n.branch = depth <= 1 ? id : branch;
    maxDepth = Math.max(maxDepth, depth);
    dfsOrder.push(id);
    n.children.sort((a, b) => nodes.get(a).created - nodes.get(b).created);
    let w = 1;
    for (const c of n.children) w += walk(c, depth + 1, n.branch);
    n.weight = w;
    return w;
  };
  walk(root, 0, root);
  for (const n of nodes.values()) {
    n.lastSeen = n.visits.length ? n.visits[n.visits.length - 1].t1 : n.created;
    n.depthNorm = maxDepth ? n.depth / maxDepth : 0;
  }

  // Trains of thought. A child that *deepens* its parent continues the parent's
  // chain (the first such child only); every other child starts a new chain that
  // branches off the parent. Like commits on a branch vs. a new branch.
  const deepens = (c, p) => (c.rel ? c.rel === "deepen" : c.specificity >= p.specificity - 0.05);
  const heads = [root];
  for (const n of nodes.values()) {
    n.stem = n.children.find((c) => deepens(nodes.get(c), n)) ?? null;
    for (const c of n.children) if (c !== n.stem) heads.push(c);
  }
  heads.sort((a, b) => nodes.get(a).created - nodes.get(b).created);
  const chains = heads.map((head, i) => {
    const from = nodes.get(head).parent;
    const chain = { id: i, head, from, nodes: [], created: nodes.get(head).created, gen: from ? nodes.get(from).chainGen + 1 : 0 };
    for (let c = head; c; c = nodes.get(c).stem) {
      const n = nodes.get(c);
      n.chain = i;
      n.k = chain.nodes.length;
      n.chainGen = chain.gen;
      chain.nodes.push(c);
    }
    return chain;
  });
  // Golden-ratio hues so neighbouring chains stay distinguishable.
  chains.forEach((c) => (c.hue = (0.55 + c.id * 0.618034) % 1));

  // Branch colors: evenly spaced hues over top-level branches.
  const branches = nodes.get(root).children;
  const branchHue = new Map([[root, 0.12]]);
  branches.forEach((b, i) => branchHue.set(b, (0.55 + i / Math.max(1, branches.length)) % 1));

  // A colour from the file goes into CSS: accept only plain hex, never url() or other CSS.
  for (const s of log.meta.speakers) if (!/^#[0-9a-f]{3,8}$/i.test(String(s.color))) s.color = "#94a3b8";
  const speakers = new Map(log.meta.speakers.map((s) => [s.id, s]));

  const segmentAt = (t) => {
    let lo = 0, hi = segments.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (segments[mid].t0 <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  const utteranceAt = (t) => {
    let lo = 0, hi = utterances.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (utterances[mid].t <= t) lo = mid; else hi = mid - 1;
    }
    return lo;
  };
  const labelAt = (id, t = Infinity) => {
    const ls = nodes.get(id).labels;
    let l = ls[0].label;
    for (const x of ls) if (x.t <= t) l = x.label;
    return l;
  };
  const ancestors = (id) => {
    const out = [];
    for (let c = id; c; c = nodes.get(c).parent) out.push(c);
    return out; // [id, parent, ..., root]
  };
  // Tree route A -> LCA -> B (inclusive). Used to make backtracking literal.
  const route = (a, b) => {
    const A = ancestors(a), B = ancestors(b);
    const inB = new Set(B);
    const up = [];
    let lca = null;
    for (const x of A) { up.push(x); if (inB.has(x)) { lca = x; break; } }
    const down = B.slice(0, B.indexOf(lca)).reverse();
    return [...up, ...down];
  };

  return {
    meta: log.meta, nodes, root, chains, segments, utterances, asides, assocs, duration,
    maxDepth, dfsOrder, branchHue, speakers,
    segmentAt, utteranceAt, labelAt, ancestors, route,
  };
}
