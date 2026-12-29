import * as THREE from "three";

// Layouts place the topic tree in space. Time is NOT an axis: the only time rule
// is structural (a child always sits after its parent along its branch). Time
// shows up through the orb walking the tree and the tree growing as you scrub.
//
// A layout returns:
//   pos:      Map topicId -> Vector3
//   edgePts:  (childId) -> Vector3[] from parent to child (drawn + walked by the orb)
//   view:     camera framing hint

const V = (x, y, z) => new THREE.Vector3(x, y, z);

function cubic(a, b, c, d, n = 14) {
  return new THREE.CubicBezierCurve3(a, b, c, d).getPoints(n);
}

// ---------------------------------------------------------------------------
// River: a sideways git graph in 3D. Each train of thought is a straight lane
// running left -> right; a new branch S-curves out of its parent into the
// nearest free lane (up/down first, then front/back).
// ---------------------------------------------------------------------------
function river(model, o) {
  // Running up or down, side-by-side branches need room for their (horizontal) labels.
  const vertical = o.flow === "tb" || o.flow === "bt";
  const s = 5.5 * o.step * (vertical ? 0.8 : 1), laneY = 2.6 * o.spread * (vertical ? 2.6 : 1), laneZ = 3.4 * o.spread;
  const pos = new Map(), lane = new Map(), occ = new Map();
  const X = (id) => model.nodes.get(id).depth * s;
  const free = (key, x0, x1) => !(occ.get(key) ?? []).some(([a, b]) => a < x1 + s * 0.6 && x0 < b + s * 0.6);
  const R = 14;

  for (const ch of model.chains) {
    const x0 = X(ch.head) - (ch.from ? s * 0.6 : 0), x1 = X(ch.nodes[ch.nodes.length - 1]);
    let cell = [0, 0];
    if (ch.from) {
      const [pj, pk] = lane.get(model.nodes.get(ch.from).chain);
      const cands = [];
      for (let j = -R; j <= R; j++)
        for (let k = o.flat ? 0 : -R; k <= (o.flat ? 0 : R); k++)
          if (j || k) cands.push([pj + j, pk + k, Math.abs(j) + 1.4 * Math.abs(k) + (j < 0 ? 0.05 : 0)]);
      cands.sort((a, b) => a[2] - b[2]);
      cell = cands.find(([j, k]) => free(`${j},${k}`, x0, x1)) ?? cands[0];
    }
    const key = `${cell[0]},${cell[1]}`;
    occ.set(key, [...(occ.get(key) ?? []), [x0, x1]]);
    lane.set(ch.id, cell);
    for (const id of ch.nodes) pos.set(id, V(X(id), cell[0] * laneY, cell[1] * laneZ));
  }

  const edgePts = (id) => {
    const n = model.nodes.get(id), a = pos.get(n.parent), b = pos.get(id);
    if (model.nodes.get(n.parent).stem === id) return [a, b];
    return cubic(a, a.clone().add(V(s * 0.55, 0, 0)), b.clone().add(V(-s * 0.55, 0, 0)), b);
  };
  // Built flowing left -> right; turn the whole river (in the screen plane) for the other directions.
  const angle = { lr: 0, tb: -Math.PI / 2, bt: Math.PI / 2, rl: Math.PI }[o.flow] ?? 0;
  if (!angle) return { pos, edgePts, view: "side" };
  const Z = V(0, 0, 1), turn = (p) => p.clone().applyAxisAngle(Z, angle);
  const turned = new Map([...pos].map(([id, p]) => [id, turn(p)]));
  return { pos: turned, edgePts: (id) => edgePts(id).map(turn), view: "side", vertical };
}

// ---------------------------------------------------------------------------
// Canopy: an organic 3D tree. Chains grow as gently curving branches; a new
// branch leaves its parent at an angle (wider for lateral moves) in whichever
// direction is emptiest, and twigs get shorter each generation.
// ---------------------------------------------------------------------------
function canopy(model, o) {
  const up = V(0, 1, 0);
  const pos = new Map(), dir = new Map();
  const placed = [];
  const tropism = 0.06;

  const grow = (ch, p0, d0, step) => {
    const pts = [];
    let p = p0.clone(), d = d0.clone();
    ch.nodes.forEach((id, i) => {
      if (i > 0 || ch.from) {
        p = p.clone().addScaledVector(d, step);
        d = d.clone().addScaledVector(up, tropism).normalize();
      }
      pts.push([id, p, d]);
    });
    return pts;
  };

  for (const ch of model.chains) {
    const step = 3.2 * o.step * Math.pow(0.86, Math.min(ch.gen, 5));
    let best;
    if (!ch.from) best = grow(ch, V(0, 0, 0), up, step);
    else {
      const bp = pos.get(ch.from), bd = dir.get(ch.from);
      const lateral = model.nodes.get(ch.head).rel === "lateral";
      const theta = THREE.MathUtils.degToRad((lateral ? 72 : 50) * Math.min(1.6, o.spread));
      const helper = Math.abs(bd.y) > 0.9 ? V(1, 0, 0) : up;
      const e1 = new THREE.Vector3().crossVectors(bd, helper).normalize();
      const e2 = new THREE.Vector3().crossVectors(bd, e1).normalize();
      let bestScore = -Infinity;
      for (let i = 0; i < 24; i++) {
        const phi = (i / 24) * Math.PI * 2 + ch.id * 2.39996;
        const side = e1.clone().multiplyScalar(Math.cos(phi)).addScaledVector(e2, Math.sin(phi));
        const d0 = bd.clone().multiplyScalar(Math.cos(theta)).addScaledVector(side, Math.sin(theta)).normalize();
        const cand = grow(ch, bp, d0, step);
        // Clearance from everything already placed, plus a mild preference for growing up.
        let clear = Infinity;
        for (const [, p] of cand) for (const q of placed) clear = Math.min(clear, p.distanceToSquared(q));
        const score = Math.sqrt(Math.min(clear, 400)) + 0.5 * d0.y;
        if (score > bestScore) { bestScore = score; best = cand; }
      }
    }
    for (const [id, p, d] of best) { pos.set(id, p); dir.set(id, d); placed.push(p); }
  }

  const edgePts = (id) => {
    const n = model.nodes.get(id), a = pos.get(n.parent), b = pos.get(id);
    if (model.nodes.get(n.parent).stem === id) return [a, b];
    // Branch leaves tangent to the parent's growth direction, then bends out.
    const ctrl = a.clone().addScaledVector(dir.get(n.parent), a.distanceTo(b) * 0.45);
    return new THREE.QuadraticBezierCurve3(a, ctrl, b).getPoints(12);
  };
  return { pos, edgePts, view: "orbit" };
}

export const LAYOUTS = {
  river: {
    name: "River",
    blurb: "Sideways git graph in 3D. Each train of thought is a straight lane of dots running left to right (or any way round: \"river: direction\"). Going deeper adds the next dot; a tangent or a return-then-new-direction S-curves out into its own lane. Flat mode makes it pure 2D.",
    make: river,
  },
  canopy: {
    name: "Canopy",
    blurb: "An organic 3D tree. Trains of thought are curving branches; tangents (lateral moves) splay out wider than deeper offshoots. The orb walks the branches, so backtracking means climbing back down to where the idea forked.",
    make: canopy,
  },
};

export function makeLayout(key, model, opts) {
  return { key, ...LAYOUTS[key], ...LAYOUTS[key].make(model, opts) };
}
