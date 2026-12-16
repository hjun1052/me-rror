// Personal blendshapes from the user's own expressions (optional scan step).
// Expression and neutral frames are both near-frontal, back-projected the same way and aligned on the
// rigid upper face, so per-frame network bias cancels in the difference.
import { CANON_POS, N_FACE, STABLE } from '../face/canonical';
import type { FaceFrame } from '../face/tracker';
import { NEIGHBORS } from '../rig/rig';
import { focalPx, unproject } from './fuse';
import { applySim, similarity, smoothstep } from './math';

export type ExpressionName = 'smile' | 'jawOpen' | 'pucker' | 'browUp' | 'browDown';
export interface ExpressionCapture { name: ExpressionName; frame: FaceFrame }

/** Returns face-vertex deltas (468*3, head frame, cm) keyed by rig shape name. */
export function computeExpressions(neutral: FaceFrame[], captures: ExpressionCapture[], hfov: number): Record<string, Float32Array> {
  if (!neutral.length || !captures.length) return {};
  const focal = focalPx(neutral[0].w, hfov);
  // Mean neutral face in the canonical head frame (+x person's left, +y up, +z forward).
  const toHead = (P: Float32Array, ref: ArrayLike<number>) => {
    const T = similarity(P, ref, STABLE);
    const o = new Float32Array(N_FACE * 3);
    for (let i = 0; i < N_FACE; i++) o.set(applySim(T, P.subarray(i * 3, i * 3 + 3)), i * 3);
    return o;
  };
  const base = new Float32Array(N_FACE * 3);
  for (const f of neutral) toHead(unproject(f, focal), CANON_POS).forEach((v, i) => { base[i] += v / neutral.length; });

  const cx = (base[1 * 3] + base[168 * 3]) / 2;
  const sideL = (i: number) => smoothstep(-1.2, 1.2, base[i * 3] - cx);
  const inner = (i: number) => 1 - smoothstep(1.2, 3.0, Math.abs(base[i * 3] - cx));
  const out: Record<string, Float32Array> = {};
  for (const c of captures) {
    const E = toHead(unproject(c.frame, focal), base);
    const d = E.map((v, i) => v - base[i]);
    denoise(d);
    const part = (f: (i: number) => number) => d.map((v, k) => v * f(Math.floor(k / 3)));
    if (c.name === 'smile') { out.mouthSmileL = part(sideL); out.mouthSmileR = part(i => 1 - sideL(i)); }
    if (c.name === 'jawOpen') out.jawOpen = d;
    if (c.name === 'pucker') out.mouthPucker = d;
    if (c.name === 'browDown') { out.browDownL = part(sideL); out.browDownR = part(i => 1 - sideL(i)); }
    if (c.name === 'browUp') {
      out.browInnerUp = part(inner);
      out.browOuterUpL = part(i => (1 - inner(i)) * sideL(i));
      out.browOuterUpR = part(i => (1 - inner(i)) * (1 - sideL(i)));
    }
  }
  return out;
}

/** Suppress tracking jitter: two Laplacian smoothing passes, then fade out tiny displacements. */
function denoise(d: Float32Array) {
  for (let pass = 0; pass < 2; pass++) {
    const src = d.slice();
    for (let i = 0; i < N_FACE; i++) {
      const nb = NEIGHBORS[i];
      if (!nb.length) continue;
      for (let k = 0; k < 3; k++) d[i * 3 + k] = 0.5 * src[i * 3 + k] + 0.5 * nb.reduce((a, j) => a + src[j * 3 + k], 0) / nb.length;
    }
  }
  for (let i = 0; i < N_FACE; i++) {
    const k = smoothstep(0.03, 0.1, Math.hypot(d[i * 3], d[i * 3 + 1], d[i * 3 + 2]));
    d[i * 3] *= k; d[i * 3 + 1] *= k; d[i * 3 + 2] *= k;
  }
}
