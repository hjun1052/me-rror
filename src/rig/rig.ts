// Procedural facial rig on the personal mesh.
// Each blendshape = a smooth weight field (harmonic interpolation of anatomical anchor points over the
// mesh graph, like bounded harmonic skinning weights) times a displacement rule (jaw rotation about the
// TMJ pivot, lip corner pulls, lid closure onto the lower lid...). Shapes are computed on THIS person's
// geometry, so proportions follow the scan. Captured personal expressions can override shapes.
import { BROW_L, BROW_R, CHEEK_L, CHEEK_R, CHIN, EYE_L, EYE_R, FACE_OVAL, FOREHEAD, LIPS, N_FACE, NOSE, NOSTRIL_L, NOSTRIL_R, openedTriangles } from '../face/canonical';
import { type HeadMesh, type V3, vget } from '../recon/head';
import { smoothstep } from '../recon/math';

export const SHAPES = [
  'jawOpen', 'mouthClose', 'mouthFunnel', 'mouthPucker', 'mouthStretch',
  'mouthSmileL', 'mouthSmileR', 'mouthFrownL', 'mouthFrownR',
  'upperLipUp', 'lowerLipDown', 'mouthRollLower',
  'browInnerUp', 'browOuterUpL', 'browOuterUpR', 'browDownL', 'browDownR',
  'eyeBlinkL', 'eyeBlinkR', 'eyeWideL', 'eyeWideR', 'eyeSquintL', 'eyeSquintR',
  'cheekSquintL', 'cheekSquintR', 'noseSneerL', 'noseSneerR',
] as const;
export type Shape = typeof SHAPES[number];
export type ShapeWeights = Partial<Record<Shape, number>>;

export interface Rig {
  deltas: Record<Shape, Float32Array>; // nVerts*3
  /** Per face vertex: how much of jawOpen mouthClose cancels (rebuild mouthClose if jawOpen is replaced). */
  closeWeight: ArrayLike<number>;
  jawMaxAngle: number; // radians at jawOpen = 1
  jawPivot: V3;
}

export const NEIGHBORS: number[][] = (() => {
  const nb = Array.from({ length: N_FACE }, () => new Set<number>());
  const t = openedTriangles();
  for (let i = 0; i < t.length; i += 3) for (let k = 0; k < 3; k++) {
    const a = t[i + k], b = t[i + (k + 1) % 3]; nb[a].add(b); nb[b].add(a);
  }
  return nb.map(s => [...s]);
})();

/** Harmonic interpolation of anchor values over the face graph (Gauss-Seidel). */
export function harmonic(anchors: [number[], number][], iters = 500): Float32Array {
  const fixed = new Map<number, number>();
  for (const [ids, v] of anchors) for (const i of ids) fixed.set(i, v);
  const w = new Float32Array(N_FACE);
  fixed.forEach((v, i) => { w[i] = v; });
  for (let it = 0; it < iters; it++) for (let i = 0; i < N_FACE; i++) {
    if (fixed.has(i)) continue;
    const nb = NEIGHBORS[i]; let s = 0;
    for (const j of nb) s += w[j];
    w[i] = nb.length ? s / nb.length : 0;
  }
  return w;
}

const LIP_ALL = [...LIPS.outerUpper, ...LIPS.outerLower, ...LIPS.innerUpper, ...LIPS.innerLower];
const CORNERS = [LIPS.cornerL, LIPS.cornerR, LIPS.innerCornerL, LIPS.innerCornerR];
const noCorners = (ids: number[]) => ids.filter(i => !CORNERS.includes(i));
const UPPER_LIP = noCorners([...LIPS.outerUpper, ...LIPS.innerUpper]);
const LOWER_LIP = noCorners([...LIPS.outerLower, ...LIPS.innerLower]);
const EYES_ALL = [...EYE_L.upper, ...EYE_L.lower, ...EYE_R.upper, ...EYE_R.lower];
const BROWS = [...BROW_L.inner, ...BROW_L.mid, ...BROW_L.outer, ...BROW_R.inner, ...BROW_R.mid, ...BROW_R.outer];
const LOWER_OVAL = [58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288];
const UPPER_OVAL = FACE_OVAL.filter(i => ![...LOWER_OVAL, 132, 361, 93, 323].includes(i));

export function buildRig(head: HeadMesh): Rig {
  const P = head.positions;
  const V = (i: number) => vget(P, i);
  const s = Math.hypot(...([0, 1, 2].map(k => V(454)[k] - V(234)[k]) as V3)) / 15.33;
  const n = head.nVerts;
  const mk = () => new Float32Array(n * 3);
  const field = (w: Float32Array, f: (i: number, p: V3) => V3) => {
    const d = mk();
    for (let i = 0; i < N_FACE; i++) if (w[i] > 1e-4) { const v = f(i, V(i)); d[i * 3] = v[0] * w[i]; d[i * 3 + 1] = v[1] * w[i]; d[i * 3 + 2] = v[2] * w[i]; }
    return d;
  };
  const constant = (w: Float32Array, v: V3) => field(w, () => v);
  const zeroFar: [number[], number][] = [[UPPER_OVAL, 0], [LOWER_OVAL, 0], [NOSE, 0], [EYES_ALL, 0], [BROWS, 0]];

  // --- Jaw: rotation about the TMJ pivot, per-vertex angle scaled by a harmonic weight.
  const jawMaxAngle = 0.3;
  const wJaw = harmonic([
    [LOWER_LIP, 1], [CHIN, 1], [LOWER_OVAL, 1], [[132, 361], 0.55], [[93, 323], 0.2], [[234, 454], 0],
    [UPPER_OVAL, 0], [UPPER_LIP, 0], [[LIPS.cornerL, LIPS.cornerR], 0.42], [[LIPS.innerCornerL, LIPS.innerCornerR], 0.5],
    [NOSE, 0], [EYES_ALL, 0], [BROWS, 0], [[...CHEEK_L, ...CHEEK_R], 0.08],
  ]);
  const pv = head.jawPivot;
  const jawOpen = field(wJaw, (i, p) => {
    const a = jawMaxAngle * wJaw[i];
    const y = p[1] - pv[1], z = p[2] - pv[2];
    const ny = y * Math.cos(a) - z * Math.sin(a), nz = y * Math.sin(a) + z * Math.cos(a);
    return [0, (ny - y) / wJaw[i], (nz - z) / wJaw[i]];
  });

  const wLips = harmonic([[LIP_ALL, 1], ...zeroFar, [CHIN, 0], [[...CHEEK_L, ...CHEEK_R], 0]]);
  const wUpper = harmonic([[UPPER_LIP, 1], [[LIPS.cornerL, LIPS.cornerR, LIPS.innerCornerL, LIPS.innerCornerR], 0.35], [LOWER_LIP, 0], ...zeroFar, [[2, 94, 97, 326], 0.2]]);
  const wLower = harmonic([[LOWER_LIP, 1], [[LIPS.cornerL, LIPS.cornerR, LIPS.innerCornerL, LIPS.innerCornerR], 0.35], [UPPER_LIP, 0], ...zeroFar, [CHIN, 0.15]]);
  const mc = head.mouth.center;

  // mouthClose cancels the jaw's effect on the lower lip region (lips meet while the jaw is open).
  // Both lips: a captured personal "아" also lifts the upper lip, which must come back for ㅁ/ㅂ/ㅍ to seal.
  const wClose = harmonic([[[...LOWER_LIP, ...UPPER_LIP], 1], [[LIPS.cornerL, LIPS.cornerR, LIPS.innerCornerL, LIPS.innerCornerR], 0.6], ...zeroFar, [CHIN, 0.25]]);
  const mouthClose = mk();
  for (let i = 0; i < N_FACE * 3; i++) mouthClose[i] = -jawOpen[i] * wClose[Math.floor(i / 3)];

  const mouthPucker = field(wLips, (_, p) => [(mc[0] - p[0]) * 0.38, (mc[1] - p[1]) * 0.15, 0.55 * s]);
  const funnel = field(wLips, (_, p) => [(mc[0] - p[0]) * 0.22, 0, 0.42 * s]);
  const funnelOpen = (w: Float32Array, dy: number) => constant(w, [0, dy * s, 0]);
  const mouthFunnel = sum(funnel, funnelOpen(wUpper, 0.16), funnelOpen(wLower, -0.24));

  const wCorners = harmonic([[CORNERS, 1], [[0, 17, 13, 14], 0], ...zeroFar, [CHIN, 0], [[...CHEEK_L, ...CHEEK_R], 0.25]]);
  const mouthStretch = sum(
    field(wCorners, (_, p) => [Math.sign(p[0]) * 0.42 * s, 0, -0.12 * s]),
    constant(wUpper, [0, -0.04 * s, -0.03 * s]), constant(wLower, [0, 0.05 * s, -0.03 * s]),
  );

  const side = (sd: 1 | -1) => {
    const corner = sd > 0 ? [LIPS.cornerL, LIPS.innerCornerL] : [LIPS.cornerR, LIPS.innerCornerR];
    const other = sd > 0 ? [LIPS.cornerR, LIPS.innerCornerR] : [LIPS.cornerL, LIPS.innerCornerL];
    const cheek = sd > 0 ? CHEEK_L : CHEEK_R;
    const eye = sd > 0 ? EYE_L : EYE_R;
    const brow = sd > 0 ? BROW_L : BROW_R;
    const wCorner = harmonic([[corner, 1], [other, 0], [[0, 17, 13, 14], 0.12], ...zeroFar, [CHIN, 0], [cheek, 0.3]]);
    const smile = field(wCorner, () => [sd * 0.42 * s, 0.62 * s, -0.3 * s]);
    const frown = field(wCorner, () => [sd * 0.08 * s, -0.34 * s, -0.04 * s]);
    const wCheek = harmonic([[cheek, 1], [eye.lower2, 0.45], [eye.lower, 0.2], [UPPER_OVAL, 0], [LOWER_OVAL, 0], [LIP_ALL, 0.1], [NOSE, 0], [eye.upper, 0], [brow.inner, 0]]);
    const cheekSq = constant(wCheek, [0, 0.26 * s, 0.08 * s]);
    const wSneer = harmonic([[sd > 0 ? NOSTRIL_L : NOSTRIL_R, 1], [[1, 4, 5, 6, 168], 0.1], [cheek, 0.25], [UPPER_OVAL, 0], [LOWER_OVAL, 0], [LIP_ALL, 0.1], [EYES_ALL, 0], [BROWS, 0]]);
    const sneer = constant(wSneer, [0, 0.2 * s, 0.03 * s]);
    // Brows
    const wOuter = harmonic([[brow.outer, 1], [brow.mid, 0.7], [brow.inner, 0.2], [eye.upper, 0.05], [FOREHEAD, 0.12], [UPPER_OVAL, 0], [NOSE, 0], [eye.lower, 0]]);
    const browOuterUp = constant(wOuter, [0, 0.5 * s, 0.02 * s]);
    const wBrow = harmonic([[[...brow.inner, ...brow.mid], 1], [brow.outer, 0.75], [eye.upper2, 0.3], [eye.upper, 0.12], [FOREHEAD, 0.1], [UPPER_OVAL, 0], [[1, 4, 5], 0], [eye.lower, 0], [sd > 0 ? BROW_R.inner : BROW_L.inner, 0]]);
    const browDown = constant(wBrow, [-sd * 0.12 * s, -0.36 * s, 0.05 * s]);
    // Lids
    const ec = (sd > 0 ? head.eyeL : head.eyeR);
    const blink = mk(), wide = mk(), squint = mk();
    for (let k = 1; k < eye.upper.length - 1; k++) {
      const u = eye.upper[k], l = eye.lower[k];
      const pu = V(u), pl = V(l);
      const target: V3 = [pl[0], pl[1] + 0.06 * s, pl[2]];
      // Keep the closed lid, and the half-closed lid, outside the eyeball.
      const mid: V3 = [(pu[0] + target[0]) / 2, (pu[1] + target[1]) / 2, (pu[2] + target[2]) / 2];
      const dm = Math.hypot(mid[0] - ec.center[0], mid[1] - ec.center[1], mid[2] - ec.center[2]);
      const push = 2 * Math.max(0, ec.radius + 0.07 - dm) + 0.05 * s;
      const dir = norm3([target[0] - ec.center[0], target[1] - ec.center[1], target[2] - ec.center[2]]);
      const d: V3 = [target[0] + dir[0] * push - pu[0], target[1] + dir[1] * push - pu[1], target[2] + dir[2] * push - pu[2]];
      blink.set(d, u * 3);
      const u2 = eye.upper2[k];
      blink.set([d[0] * 0.35, d[1] * 0.35, d[2] * 0.35], u2 * 3);
      blink.set([0, 0.05 * s, 0.02 * s], l * 3);
      wide.set([0, 0.13 * s, 0.03 * s], u * 3); wide.set([0, 0.08 * s, 0.01 * s], u2 * 3);
      squint.set([0, 0.13 * s, 0.02 * s], l * 3); squint.set([0, 0.07 * s, 0.01 * s], eye.lower2[k] * 3);
    }
    return { smile, frown, cheekSq, sneer, browOuterUp, browDown, blink, wide, squint };
  };
  const L = side(1), R = side(-1);
  const wInner = harmonic([[[...BROW_L.inner, ...BROW_R.inner], 1], [[...BROW_L.mid, ...BROW_R.mid], 0.45], [[...BROW_L.outer, ...BROW_R.outer], 0.1], [[168, 6], 0.25], [[...EYE_L.upper, ...EYE_R.upper], 0.06], [FOREHEAD, 0.15], [UPPER_OVAL, 0], [[1, 4, 5], 0], [[...EYE_L.lower, ...EYE_R.lower], 0]]);

  const deltas: Record<Shape, Float32Array> = {
    jawOpen, mouthClose, mouthFunnel, mouthPucker, mouthStretch,
    mouthSmileL: L.smile, mouthSmileR: R.smile, mouthFrownL: L.frown, mouthFrownR: R.frown,
    upperLipUp: constant(wUpper, [0, 0.22 * s, 0.05 * s]),
    lowerLipDown: constant(wLower, [0, -0.26 * s, 0.05 * s]),
    mouthRollLower: constant(wLower, [0, 0.16 * s, -0.3 * s]),
    browInnerUp: constant(wInner, [0, 0.55 * s, 0.03 * s]),
    browOuterUpL: L.browOuterUp, browOuterUpR: R.browOuterUp, browDownL: L.browDown, browDownR: R.browDown,
    eyeBlinkL: L.blink, eyeBlinkR: R.blink, eyeWideL: L.wide, eyeWideR: R.wide, eyeSquintL: L.squint, eyeSquintR: R.squint,
    cheekSquintL: L.cheekSq, cheekSquintR: R.cheekSq, noseSneerL: L.sneer, noseSneerR: R.sneer,
  };
  for (const d of Object.values(deltas)) propagateToShell(head, d);
  return { deltas, jawMaxAngle, jawPivot: head.jawPivot, closeWeight: wClose };
}

/** Shell vertices follow the face-oval vertex they grew from, fading out along the shell. */
export function propagateToShell(head: HeadMesh, d: Float32Array) {
  for (let i = N_FACE; i < head.nVerts; i++) {
    const k = 1 - smoothstep(0, 0.15, head.shellT[i]);
    if (k <= 0) { d[i * 3] = d[i * 3 + 1] = d[i * 3 + 2] = 0; continue; }
    const src = head.shellSource[i];
    for (let c = 0; c < 3; c++) d[i * 3 + c] = d[src * 3 + c] * k;
  }
}

function sum(...ds: Float32Array[]) { const o = new Float32Array(ds[0].length); for (const d of ds) for (let i = 0; i < o.length; i++) o[i] += d[i]; return o; }
function norm3(v: V3): V3 { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; }
