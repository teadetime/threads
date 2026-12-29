import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { makeLayout } from "./layouts.js";

export function nodeColor(model, id, by = "thread") {
  const n = model.nodes.get(id);
  if (by === "speaker") return new THREE.Color(model.speakers.get(n.by)?.color ?? "#fff");
  if (by === "branch") {
    const h = model.branchHue.get(n.branch) ?? 0.12;
    return new THREE.Color().setHSL(h, id === model.root ? 0.1 : 0.7, 0.6);
  }
  return new THREE.Color().setHSL(model.chains[n.chain].hue, 0.75, 0.62);
}

export const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const smooth = (x) => x * x * (3 - 2 * x);

// A polyline you can sample by arc length.
function polyline(pts) {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + pts[i].distanceTo(pts[i - 1]));
  const total = cum[cum.length - 1];
  return (f) => {
    if (total < 1e-6) return pts[0].clone();
    const L = f * total;
    let i = 1;
    while (i < cum.length - 1 && cum[i] < L) i++;
    const seg = cum[i] - cum[i - 1] || 1;
    return pts[i - 1].clone().lerp(pts[i], (L - cum[i - 1]) / seg);
  };
}

export class Viewer {
  constructor(container) {
    this.container = container;
    this.t = 0;
    this.onJump = () => {};

    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: true }));
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    container.appendChild(r.domElement);
    // A GPU reset (e.g. the in-browser topic model crashing the GPU) loses the WebGL
    // context. three.js restores the context itself; rebuild the scene on top of it.
    r.domElement.addEventListener("webglcontextrestored", () => this.model && this.build());

    this.labels = new CSS2DRenderer();
    Object.assign(this.labels.domElement.style, { position: "absolute", inset: "0", pointerEvents: "none" });
    container.appendChild(this.labels.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05060a);
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 8000);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.enableDamping = true;

    this.composer = new EffectComposer(r);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.9, 0.35, 0.45);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());

    this.lineMats = [];
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    // While the in-browser pipeline runs it shares this GPU: drop to a few fps so
    // the scene stays visible without starving Whisper/WebLLM (measured ~4x slower).
    this.busy = false;
    let last = 0;
    const loop = (now) => {
      if (!this.busy || now - last > 250) { last = now; this.frame(); }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    this.composer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    for (const m of this.lineMats) m.resolution.set(w, h);
  }

  set(model, layoutKey, opts, { resetCamera = false } = {}) {
    const changed = layoutKey !== this.layoutKey || model !== this.model;
    this.model = model;
    this.layoutKey = layoutKey;
    this.opts = opts;
    this.bloom.strength = opts.bloom;
    this.build();
    if (resetCamera || changed) this.resetCamera();
  }

  // Frame the whole tree.
  resetCamera() {
    const box = new THREE.Box3();
    for (const p of this.L.pos.values()) box.expandByPoint(p);
    const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3());
    const r = Math.max(size.x, size.y, size.z, 10);
    // Fit both the vertical and horizontal field of view (side panels eat ~35% of the width).
    const vt = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)), ht = vt * this.camera.aspect * 0.65;
    const w = this.L.view === "side" ? size.x : Math.hypot(size.x, size.z);
    const dist = Math.max(w / 2 / ht, size.y / 2 / vt, 10) * 1.15 + (this.L.view === "side" ? size.z / 2 : 0);
    this.controls.target.copy(c);
    if (this.L.view === "side") this.camera.position.copy(c).add(new THREE.Vector3(0, dist * 0.3, dist));
    else this.camera.position.copy(c).add(new THREE.Vector3(dist * 0.7, dist * 0.2, dist * 0.7));
    this.controls.update();
  }

  build() {
    if (this.group) {
      this.scene.remove(this.group);
      // CSS2D labels are DOM nodes; removing the group doesn't remove them, so do it here
      // (otherwise every rebuild leaves a frozen copy of all labels on screen).
      this.group.traverse((o) => { o.element?.remove(); o.geometry?.dispose(); o.material?.dispose?.(); });
    }
    this.lineMats = [];
    const g = (this.group = new THREE.Group());
    this.scene.add(g);
    const M = this.model, o = this.opts;
    const L = (this.L = makeLayout(this.layoutKey, M, o));
    const col = (id) => nodeColor(M, id, o.colorBy);
    const lineMat = (params) => {
      const m = new LineMaterial({ worldUnits: false, ...params });
      m.resolution.set(this.container.clientWidth, this.container.clientHeight);
      this.lineMats.push(m);
      return m;
    };

    // --- Branches (tree edges), revealed in creation order ---------------------
    const kids = [...M.nodes.keys()].filter((id) => M.nodes.get(id).parent)
      .sort((a, b) => M.nodes.get(a).created - M.nodes.get(b).created);
    const EP = [], EC = [];
    this.edgeTimes = [];
    this.edgeCum = [];
    this.edgePts = new Map();
    for (const id of kids) {
      const pts = L.edgePts(id);
      this.edgePts.set(id, pts);
      const c = col(id);
      for (let k = 0; k < pts.length - 1; k++) {
        EP.push(pts[k].x, pts[k].y, pts[k].z, pts[k + 1].x, pts[k + 1].y, pts[k + 1].z);
        EC.push(c.r, c.g, c.b, c.r, c.g, c.b);
      }
      this.edgeTimes.push(M.nodes.get(id).created);
      this.edgeCum.push(EP.length / 6);
    }
    const mkEdges = (params) => {
      const geo = new LineSegmentsGeometry();
      geo.setPositions(EP);
      geo.setColors(EC);
      return new LineSegments2(geo, lineMat({ vertexColors: true, ...params }));
    };
    this.edges = mkEdges({ linewidth: o.branchWidth, transparent: true, opacity: 0.8 });
    this.edgeGhost = mkEdges({ linewidth: 1, transparent: true, opacity: 0.12, depthWrite: false });
    g.add(this.edges, this.edgeGhost);

    // --- Dots + labels ----------------------------------------------------------
    this.nodeObjs = new Map();
    const dotGeo = new THREE.SphereGeometry(1, 14, 10);
    for (const [id, n] of M.nodes) {
      const head = M.chains[n.chain].head === id;
      const mesh = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color: col(id), transparent: true }));
      mesh.position.copy(L.pos.get(id));
      const base = o.dotSize * (head ? 1.35 : 1);
      g.add(mesh);
      const el = document.createElement("div");
      el.className = "label" + (head ? " head" : "") + (L.view === "side" && !L.vertical ? " tilt" : "");
      const txt = document.createElement("span");
      el.appendChild(txt);
      el.style.setProperty("--c", "#" + col(id).getHexString());
      el.title = `${n.summary || ""}\nraised ${fmtTime(n.created)} by ${M.speakers.get(n.by)?.name ?? "?"} · ${n.visits.length} visit(s) · ${n.rel ?? "root"}`.trim();
      el.addEventListener("click", () => {
        const v = n.visits.find((v) => v.t0 > this.t + 1) ?? n.visits[0];
        this.onJump(v ? v.t0 : n.created);
      });
      const label = new CSS2DObject(el);
      label.position.copy(mesh.position);
      label.center.set(-0.08, 0.5);
      g.add(label);
      this.nodeObjs.set(id, { mesh, label, el, txt, base, head, text: "" });
    }

    // --- Associations: sparse dashed arcs, never affect layout ------------------
    this.assocObjs = M.assocs.map((e) => {
      const a = L.pos.get(e.a), b = L.pos.get(e.b);
      const mid = a.clone().lerp(b, 0.5).add(new THREE.Vector3(0, a.distanceTo(b) * 0.3, 0));
      const geo = new THREE.BufferGeometry().setFromPoints(new THREE.QuadraticBezierCurve3(a, mid, b).getPoints(32));
      const line = new THREE.Line(geo, new THREE.LineDashedMaterial({ color: 0xfde68a, dashSize: 0.5, gapSize: 0.4, transparent: true, opacity: 0.45 }));
      line.computeLineDistances();
      g.add(line);
      return { e, line };
    });

    // --- Asides: tiny beads hanging off their topic -------------------------------
    const beadGeo = new THREE.OctahedronGeometry(0.22);
    const perNode = new Map();
    this.asideObjs = M.asides.map((e) => {
      const k = (perNode.get(e.node) ?? 0) + 1;
      perNode.set(e.node, k);
      const m = new THREE.Mesh(beadGeo, new THREE.MeshBasicMaterial({ color: 0xffffff }));
      m.position.copy(L.pos.get(e.node)).add(new THREE.Vector3(0, -0.9 * k, 0));
      const el = document.createElement("div");
      el.className = "label aside";
      el.textContent = e.label;
      const lab = new CSS2DObject(el);
      lab.position.copy(m.position);
      lab.center.set(-0.15, 0.5);
      g.add(m, lab);
      return { e, m, lab };
    });

    // --- The orb walks the tree ----------------------------------------------------
    const segs = M.segments;
    const routeCache = new Map();
    const routeFn = (i) => {
      if (routeCache.has(i)) return routeCache.get(i);
      const a = segs[i].node, b = segs[i + 1].node;
      const w = o.routed ? M.route(a, b) : [a, b];
      let pts = [L.pos.get(w[0])];
      for (let j = 0; j < w.length - 1; j++) {
        const x = w[j], y = w[j + 1];
        let leg;
        if (o.routed && M.nodes.get(y).parent === x) leg = this.edgePts.get(y);
        else if (o.routed && M.nodes.get(x).parent === y) leg = [...this.edgePts.get(x)].reverse();
        else leg = [L.pos.get(x), L.pos.get(y)];
        pts = pts.concat(leg.slice(1));
      }
      const f = polyline(pts);
      routeCache.set(i, f);
      return f;
    };
    const len = (s) => s.t1 - s.t0;
    this.pathPos = (t) => {
      const i = M.segmentAt(t), s = segs[i];
      if (i > 0) {
        const tau = Math.min(o.transition, 0.9 * len(segs[i - 1]), 0.9 * len(s));
        if (t < s.t0 + tau / 2) return routeFn(i - 1)(smooth(0.5 + (t - s.t0) / tau));
      }
      if (i < segs.length - 1) {
        const tau = Math.min(o.transition, 0.9 * len(s), 0.9 * len(segs[i + 1]));
        if (t > s.t1 - tau / 2) return routeFn(i)(smooth((t - (s.t1 - tau / 2)) / tau));
      }
      return L.pos.get(s.node).clone();
    };
    this.colorAt = (t) => {
      if (o.colorBy === "speaker") {
        const u = M.utterances[M.utteranceAt(t)];
        return new THREE.Color(M.speakers.get(u?.speaker)?.color ?? "#fff");
      }
      return col(segs[M.segmentAt(t)].node);
    };

    // Sample the walk once; the trail shows a window of it.
    const N = Math.round(Math.min(40000, Math.max(400, M.duration * 4)));
    this.sampleT = new Float32Array(N);
    this.samples = [];
    this.sampleC = [];
    for (let i = 0; i < N; i++) {
      const t = (i / (N - 1)) * M.duration;
      this.sampleT[i] = t;
      this.samples.push(this.pathPos(t));
      this.sampleC.push(this.colorAt(t));
    }
    const maxPts = o.trail === "full" ? N : Math.min(N, Math.ceil(o.trailLength * (N / M.duration)) + 2);
    const tg = new LineGeometry();
    tg.setPositions(new Float32Array(maxPts * 3));
    tg.setColors(new Float32Array(maxPts * 3));
    this.trail = new Line2(tg, lineMat({ linewidth: o.trailWidth, vertexColors: true, transparent: true, depthWrite: false }));
    this.trail.frustumCulled = false;
    this.trailMax = maxPts;
    g.add(this.trail);

    this.orb = new THREE.Mesh(new THREE.SphereGeometry(o.dotSize * 1.6, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    this.halo = new THREE.Mesh(new THREE.SphereGeometry(o.dotSize * 3.5, 20, 14), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.1, depthWrite: false }));
    g.add(this.orb, this.halo);
  }

  setTime(t) { this.t = Math.min(Math.max(0, t), this.model?.duration ?? 0); }

  updateTrail(idx) {
    const o = this.opts;
    this.trail.visible = o.trail !== "off";
    if (!this.trail.visible) return;
    const from = o.trail === "full" ? 0 : Math.max(0, idx - this.trailMax + 1);
    const count = idx - from + 1;
    const geo = this.trail.geometry;
    const P = geo.attributes.instanceStart.data.array;
    const C = geo.attributes.instanceColorStart.data.array;
    const full = o.trail === "full";
    for (let j = 0; j < count - 1; j++) {
      const a = this.samples[from + j], b = this.samples[from + j + 1];
      // Fade the tail: older samples darker (reads as transparency on black).
      const fa = full ? 0.7 : Math.pow(j / count, 1.5), fb = full ? 0.7 : Math.pow((j + 1) / count, 1.5);
      const ca = this.sampleC[from + j], cb = this.sampleC[from + j + 1];
      P.set([a.x, a.y, a.z, b.x, b.y, b.z], j * 6);
      C.set([ca.r * fa, ca.g * fa, ca.b * fa, cb.r * fb, cb.g * fb, cb.b * fb], j * 6);
    }
    geo.attributes.instanceStart.data.needsUpdate = true;
    geo.attributes.instanceColorStart.data.needsUpdate = true;
    geo.instanceCount = Math.max(0, count - 1);
  }

  update() {
    const M = this.model, o = this.opts, t = this.t;
    const now = performance.now() / 1000;

    let lo = 0, hi = this.sampleT.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (this.sampleT[mid] <= t) lo = mid; else hi = mid - 1; }
    this.updateTrail(lo);

    const orbPos = this.pathPos(t);
    this.orb.position.copy(orbPos);
    this.halo.position.copy(orbPos);
    const oc = this.colorAt(t).lerp(new THREE.Color(1, 1, 1), 0.5);
    this.orb.material.color.copy(oc);
    this.halo.material.color.copy(oc);
    this.halo.scale.setScalar(1 + 0.15 * Math.sin(now * 4));

    let nE = 0;
    while (nE < this.edgeTimes.length && this.edgeTimes[nE] <= t) nE++;
    this.edges.geometry.instanceCount = nE ? this.edgeCum[nE - 1] : 0;
    this.edgeGhost.visible = o.ghost;

    const active = M.segments[M.segmentAt(t)].node;
    const anc = new Set(M.ancestors(active));
    for (const [id, obj] of this.nodeObjs) {
      const n = M.nodes.get(id);
      const born = n.created <= t;
      let recent = -Infinity;
      for (const v of n.visits) if (v.t0 <= t) recent = Math.min(v.t1, t);
      const isActive = id === active;
      obj.mesh.visible = born || o.ghost;
      obj.mesh.material.opacity = born ? 1 : 0.2;
      obj.mesh.scale.setScalar(obj.base * (isActive ? 1.7 + 0.25 * Math.sin(now * 5) : 1));

      let show = (born || o.ghost) && o.labels !== "none";
      if (o.labels === "smart" && !isActive && !anc.has(id)) show = born && (obj.head || t - recent < 120);
      obj.label.visible = show;
      const text = M.labelAt(id, born ? t : Infinity);
      if (text !== obj.text) { obj.txt.textContent = text; obj.text = text; }
      obj.el.classList.toggle("active", isActive);
      obj.el.classList.toggle("ancestor", !isActive && anc.has(id));
      obj.el.classList.toggle("future", !born);
    }

    for (const { e, line } of this.assocObjs) line.visible = o.assoc && e.t <= t;
    for (const { e, m, lab } of this.asideObjs) { m.visible = e.t <= t; lab.visible = e.t <= t && o.labels !== "none"; }

    if (o.follow) {
      const next = this.controls.target.clone().lerp(orbPos, 0.06);
      this.camera.position.add(next.clone().sub(this.controls.target));
      this.controls.target.copy(next);
    }
  }

  frame() {
    if (!this.model) return;
    this.update();
    this.controls.update();
    this.composer.render();
    this.labels.render(this.scene, this.camera);
  }
}
