// Builds the renderable head: the fused face (observed) plus a skull "shell" that closes the head.
// The shell starts at the face oval and sweeps back around an anatomical-prior ellipsoid; it is
// optionally carved to the person's silhouette (visual hull) and textured from side views where seen.
// Anything never observed (back of the head) is an inferred placeholder, flagged via `shellT`.
import { CANON_POS, CANON_UV, EYE_L, EYE_R, FACE_OVAL, LIPS, N_FACE, openedTriangles } from '../face/canonical';
import { smoothstep } from './math';

export const SHELL_RINGS = 18;
const RING = FACE_OVAL.length + 1; // +1 seam duplicate

export type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const norm = (a: V3): V3 => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const vget = (P: ArrayLike<number>, i: number): V3 => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]];

function slerp(a: V3, b: V3, t: number): V3 {
  const om = Math.acos(Math.max(-1, Math.min(1, dot(a, b))));
  if (om < 1e-4) return a;
  const sa = Math.sin((1 - t) * om) / Math.sin(om), sb = Math.sin(t * om) / Math.sin(om);
  return norm([a[0] * sa + b[0] * sb, a[1] * sa + b[1] * sb, a[2] * sa + b[2] * sb]);
}

export interface EyeRig { center: V3; radius: number; irisRadius: number }
export interface HeadMesh {
  positions: Float32Array;
  uvs: Float32Array; // texture atlas: face in u∈[0,.5], shell in u∈[.5,1]
  index: Uint32Array;
  nVerts: number;
  /** Shell vertex -> face-oval vertex it grows from (-1 for face verts). */
  shellSource: Int32Array;
  /** 0 on the face, 0..1 along the shell from the face oval to the back pole. */
  shellT: Float32Array;
  center: V3; radii: V3;
  eyeL: EyeRig; eyeR: EyeRig;
  mouth: { center: V3; width: number; upperInner: V3; lowerInner: V3 };
  jawPivot: V3;
}

/** verts: fused landmarks (478*3) in the canonical-aligned head frame. */
/**
 * Closed-mouth rest pose: MediaPipe often reports a small inner-lip gap for closed lips, which would show the
 * teeth at rest. If the scanned gap is small, meet the inner lip contours at their midline.
 */
export function closeRestLips(verts: Float32Array, maxGapCm = 0.45): Float32Array {
  const out = verts.slice();
  const up = LIPS.innerUpper.slice(1, -1), lo = LIPS.innerLower.slice(1, -1);
  const gap = vget(verts, 13)[1] - vget(verts, 14)[1];
  if (gap <= 0 || gap > maxGapCm) return out;
  up.forEach((u, k) => {
    const l = lo[k];
    for (let c = 0; c < 3; c++) {
      const m = (verts[u * 3 + c] + verts[l * 3 + c]) / 2;
      out[u * 3 + c] = m + (c === 1 ? 0.01 : 0); out[l * 3 + c] = m - (c === 1 ? 0.01 : 0);
    }
  });
  return out;
}

export function buildHead(verts: Float32Array): HeadMesh {
  const C = (i: number) => vget(CANON_POS, i);
  const V = (i: number) => vget(verts, i);
  const sx = len(sub(V(454), V(234))) / len(sub(C(454), C(234)));
  const sy = len(sub(V(10), V(152))) / len(sub(C(10), C(152)));
  const s = (sx + sy) / 2;
  const center: V3 = [0, 2.0 * sy, -4.2 * s];
  const radii: V3 = [7.9 * sx, 11.0 * sy, 9.9 * s];
  const ellR = (d: V3) => 1 / Math.sqrt((d[0] / radii[0]) ** 2 + (d[1] / radii[1]) ** 2 + (d[2] / radii[2]) ** 2);
  const pole = norm([0, 0.25, -1]);

  const nShell = RING * (SHELL_RINGS - 1) + 1;
  const nVerts = N_FACE + nShell;
  const positions = new Float32Array(nVerts * 3);
  const uvs = new Float32Array(nVerts * 2);
  const shellSource = new Int32Array(nVerts).fill(-1);
  const shellT = new Float32Array(nVerts);
  positions.set(verts.subarray(0, N_FACE * 3));
  for (let i = 0; i < N_FACE; i++) { uvs[i * 2] = CANON_UV[i * 2] * 0.5; uvs[i * 2 + 1] = CANON_UV[i * 2 + 1]; }

  // Rings: k = 0 duplicates the face oval (different UVs), k = 1.. sweep toward the pole.
  for (let k = 0; k < SHELL_RINGS - 1; k++) {
    const t = Math.pow(k / (SHELL_RINGS - 1), 1.35);
    for (let j = 0; j < RING; j++) {
      const src = FACE_OVAL[j % FACE_OVAL.length];
      const p = V(src), d0 = norm(sub(p, center));
      const d = slerp(d0, pole, t);
      // Below the ears the skull tucks in under the jaw toward the neck instead of bulging out.
      const under = smoothstep(V(234)[1], V(152)[1], p[1]);
      const rTarget = ellR(d) * (1 - under) + Math.min(ellR(d), len(sub(p, center))) * 0.86 * under;
      const r = len(sub(p, center)) * (1 - smoothstep(0, 0.3, t)) + rTarget * smoothstep(0, 0.3, t);
      const vi = N_FACE + k * RING + j;
      positions.set([center[0] + d[0] * r, center[1] + d[1] * r, center[2] + d[2] * r], vi * 3);
      uvs[vi * 2] = 0.5 + 0.5 * (j / (RING - 1)); uvs[vi * 2 + 1] = 1 - t;
      shellSource[vi] = src; shellT[vi] = t;
    }
  }
  const poleIdx = nVerts - 1;
  const pr = ellR(pole);
  positions.set([center[0] + pole[0] * pr, center[1] + pole[1] * pr, center[2] + pole[2] * pr], poleIdx * 3);
  uvs.set([0.75, 0], poleIdx * 2); shellT[poleIdx] = 1; shellSource[poleIdx] = 10;

  const index: number[] = openedTriangles();
  const shellTris: number[] = [];
  for (let k = 0; k < SHELL_RINGS - 2; k++) for (let j = 0; j < RING - 1; j++) {
    const a = N_FACE + k * RING + j, b = a + 1, c = a + RING + 1, d = a + RING;
    shellTris.push(a, b, c, a, c, d);
  }
  const last = N_FACE + (SHELL_RINGS - 2) * RING;
  for (let j = 0; j < RING - 1; j++) shellTris.push(last + j, last + j + 1, poleIdx);
  // Orient shell triangles outward (away from the head centre).
  let votes = 0;
  for (let t = 0; t < shellTris.length; t += 3) {
    const [a, b, c] = [shellTris[t], shellTris[t + 1], shellTris[t + 2]].map(i => vget(positions, i));
    const u = sub(b, a), v = sub(c, a);
    const n: V3 = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    votes += Math.sign(dot(n, sub(a, center)));
  }
  if (votes < 0) for (let t = 0; t < shellTris.length; t += 3) [shellTris[t + 1], shellTris[t + 2]] = [shellTris[t + 2], shellTris[t + 1]];
  index.push(...shellTris);

  // Eyes: eyeball centre under the iris, depth fitted so the lid margin sits on the sphere.
  const fitEye = (eye: typeof EYE_L): EyeRig => {
    const iris = V(eye.iris[0]);
    const irisRadius = eye.iris.slice(1).reduce((a, i) => a + len(sub(V(i), iris)), 0) / 4;
    const radius = 1.2 * s;
    const lids = [...eye.upper.slice(2, 7), ...eye.lower.slice(2, 7)].map(V);
    let bestZ = iris[2] - radius, bestE = Infinity;
    for (let z = iris[2] - 2.5 * radius; z < iris[2]; z += 0.01) {
      const e = lids.reduce((a, p) => a + (len(sub(p, [iris[0], iris[1], z])) - radius - 0.04) ** 2, 0);
      if (e < bestE) { bestE = e; bestZ = z; }
    }
    // Never let the eyeball poke through the lid margin.
    const minGap = Math.min(...lids.map(p => len(sub(p, [iris[0], iris[1], bestZ])) - radius));
    if (minGap < 0.02) bestZ -= 0.02 - minGap;
    return { center: [iris[0], iris[1], bestZ], radius, irisRadius };
  };

  const ui = V(13), li = V(14);
  const mouth = {
    center: [(ui[0] + li[0]) / 2, (ui[1] + li[1]) / 2, (ui[2] + li[2]) / 2] as V3,
    width: len(sub(V(LIPS.innerCornerL), V(LIPS.innerCornerR))),
    upperInner: ui, lowerInner: li,
  };
  const ear = [(V(234)[1] + V(454)[1]) / 2, (V(234)[2] + V(454)[2]) / 2];
  return {
    positions, uvs, index: new Uint32Array(index), nVerts, shellSource, shellT, center, radii,
    eyeL: fitEye(EYE_L), eyeR: fitEye(EYE_R), mouth,
    jawPivot: [0, ear[0] - 0.4 * s, ear[1] - 0.8 * s],
  };
}
