// Multi-view face geometry fusion.
//
// Each tracked frame gives 478 landmarks: x,y are image measurements (accurate), z is a per-frame
// network estimate (weak). We (1) back-project every frame into metric camera space with a pinhole
// model (undoing perspective magnification), (2) estimate each frame's head pose, then (3) solve for one
// shared 3D shape that best explains ALL frames, trusting image-plane axes far more than depth and
// weighting each vertex by how directly that view sees it. A side view therefore pins down nose/cheek
// depth that a frontal view cannot. Steps 2-3 alternate (a small bundle adjustment with known topology).
import { CANON_POS, N_FACE, N_LM, STABLE, openedTriangles } from '../face/canonical';
import type { FaceFrame } from '../face/tracker';
import { similarity, applySim, mulV, transpose, solve3, vertexNormals, type Sim } from './math';

const FACE_IDX = Array.from({ length: N_FACE }, (_, i) => i);
const TRIS = openedTriangles();
export const FUSE_OPTS = { depthWeight: 0.2 }; // trust in MediaPipe's per-frame z relative to x/y (tunable for eval)

export const focalPx = (w: number, hfovDeg: number) => (w / 2) / Math.tan((hfovDeg * Math.PI) / 360);

/** Back-project normalized landmarks to camera space (cm; x right, y down, z forward). */
export function unproject(f: FaceFrame, focal: number): Float32Array {
  const L = new Float32Array(N_LM * 3);
  for (let i = 0; i < N_LM; i++) { L[i * 3] = f.lm[i * 3] * f.w; L[i * 3 + 1] = f.lm[i * 3 + 1] * f.h; L[i * 3 + 2] = f.lm[i * 3 + 2] * f.w; }
  const s = similarity(CANON_POS, L, FACE_IDX).s; // px per canonical cm at the face's distance
  const Z0 = focal / s;
  let zm = 0; for (let i = 0; i < N_FACE; i++) zm += L[i * 3 + 2]; zm /= N_FACE;
  const P = new Float32Array(N_LM * 3);
  for (let i = 0; i < N_LM; i++) {
    const d = Z0 + (L[i * 3 + 2] - zm) / s;
    P[i * 3] = ((L[i * 3] - f.w / 2) * d) / focal;
    P[i * 3 + 1] = ((L[i * 3 + 1] - f.h / 2) * d) / focal;
    P[i * 3 + 2] = d;
  }
  return P;
}

/** How directly camera sees each vertex (0..1), given shape M posed by T. */
function visibility(M: Float32Array, normals: Float32Array, T: Sim): Float32Array {
  const v = new Float32Array(N_LM);
  for (let i = 0; i < N_LM; i++) {
    const p = applySim(T, [M[i * 3], M[i * 3 + 1], M[i * 3 + 2]]);
    const n = mulV(T.R, i < N_FACE ? [normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]] : [0, 0, 1]);
    const len = Math.hypot(p[0], p[1], p[2]);
    const facing = -(n[0] * p[0] + n[1] * p[1] + n[2] * p[2]) / len;
    const k = Math.min(1, Math.max(0, (facing - 0.15) / 0.55));
    v[i] = 0.02 + k * k;
  }
  return v;
}

export function poseFor(M: Float32Array, P: Float32Array, normals?: Float32Array): Sim {
  let T = similarity(M, P, STABLE);
  if (normals) {
    const vis = visibility(M, normals, T);
    T = similarity(M, P, FACE_IDX, FACE_IDX.map(i => vis[i]));
  }
  return T;
}

export interface FusionInput { frame: FaceFrame; quality: number }
export interface FusionResult {
  verts: Float32Array; // N_LM*3, canonical-aligned head frame, ~cm
  normals: Float32Array; // N_FACE*3
  focal: number;
  /** Mean reprojection error (px) of the fused shape vs. a single frontal frame's shape, over all frames. */
  errFused: number; errSingle: number;
  frameErr: number[];
}

/** Reprojection error in px of shape M against frame observations (pose re-fit per frame). */
function reprojError(M: Float32Array, normals: Float32Array, frames: { f: FaceFrame; P: Float32Array }[], focal: number) {
  const per = frameErrors(M, normals, frames, focal);
  return per.reduce((a, b) => a + b, 0) / Math.max(1, per.length);
}

/** Reprojection error (px) of one frame against a fused shape. */
export function frameError(M: Float32Array, frame: FaceFrame, focal: number) {
  return frameErrors(M, vertexNormals(M, TRIS, N_FACE), [{ f: frame, P: unproject(frame, focal) }], focal)[0];
}

/** Mean landmark reprojection error (px) per frame. */
function frameErrors(M: Float32Array, normals: Float32Array, frames: { f: FaceFrame; P: Float32Array }[], focal: number) {
  return frames.map(({ f, P }) => {
    let e = 0, n = 0;
    const T = poseFor(M, P, normals);
    const vis = visibility(M, normals, T);
    for (let i = 0; i < N_FACE; i++) {
      if (vis[i] < 0.3) continue;
      const p = applySim(T, [M[i * 3], M[i * 3 + 1], M[i * 3 + 2]]);
      const u = (focal * p[0]) / p[2] + f.w / 2, v = (focal * p[1]) / p[2] + f.h / 2;
      e += Math.hypot(u - f.lm[i * 3] * f.w, v - f.lm[i * 3 + 1] * f.h); n++;
    }
    return e / Math.max(1, n);
  });
}

export function fuse(inputs: FusionInput[], hfov: number, iterations = 8): FusionResult {
  const f0 = inputs[0].frame;
  const focal = focalPx(f0.w, hfov);
  const frames = inputs.map(o => ({ f: o.frame, q: o.quality, P: unproject(o.frame, focal) }));
  // Initialise from the most frontal frame, rotated into the canonical frame.
  const front = frames.reduce((a, b) => (Math.hypot(b.f.yaw, b.f.pitch) < Math.hypot(a.f.yaw, a.f.pitch) ? b : a));
  const toCanon = (X: Float32Array) => {
    const T = similarity(X, CANON_POS, STABLE, undefined, false);
    const out = new Float32Array(X.length);
    for (let i = 0; i < X.length / 3; i++) out.set(applySim(T, [X[i * 3], X[i * 3 + 1], X[i * 3 + 2]]), i * 3);
    return out;
  };
  const single = toCanon(front.P);
  let M = single.slice();
  let normals = vertexNormals(M, TRIS, N_FACE);

  for (let it = 0; it < iterations; it++) {
    const A = new Float64Array(N_LM * 9), b = new Float64Array(N_LM * 3);
    for (const { P, q } of frames) {
      const T = poseFor(M, P, it > 0 ? normals : undefined);
      const vis = visibility(M, normals, T);
      const Rt = transpose(T.R);
      // Rᵀ D R with D = diag(1, 1, FUSE_OPTS.depthWeight) in camera axes.
      const RtDR: number[] = new Array(9);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++)
        RtDR[r * 3 + c] = T.R[r] * T.R[c] + T.R[3 + r] * T.R[3 + c] + FUSE_OPTS.depthWeight * T.R[6 + r] * T.R[6 + c];
      for (let i = 0; i < N_LM; i++) {
        // Iris points only from near-frontal views.
        const w = q * vis[i] * (i >= N_FACE && Math.abs(Math.atan2(T.R[2], -T.R[8])) > 0.4 ? 0 : 1);
        if (w < 1e-4) continue;
        const r = [P[i * 3] - T.t[0], P[i * 3 + 1] - T.t[1], P[i * 3 + 2] - T.t[2]];
        const Dr = [r[0], r[1], FUSE_OPTS.depthWeight * r[2]];
        const RtDr = mulV(Rt, Dr);
        for (let k = 0; k < 9; k++) A[i * 9 + k] += w * T.s * T.s * RtDR[k];
        for (let k = 0; k < 3; k++) b[i * 3 + k] += w * T.s * RtDr[k];
      }
    }
    const next = new Float32Array(N_LM * 3);
    for (let i = 0; i < N_LM; i++) {
      const lam = 1e-3 * (A[i * 9] + A[i * 9 + 4] + A[i * 9 + 8] + 1e-6);
      const Ai = Array.from(A.subarray(i * 9, i * 9 + 9)); Ai[0] += lam; Ai[4] += lam; Ai[8] += lam;
      const bi = [b[i * 3] + lam * M[i * 3], b[i * 3 + 1] + lam * M[i * 3 + 1], b[i * 3 + 2] + lam * M[i * 3 + 2]];
      next.set(solve3(Ai, bi), i * 3);
    }
    M = toCanon(next);
    normals = vertexNormals(M, TRIS, N_FACE);
  }
  const sub = frames.filter((_, i) => i % Math.ceil(frames.length / 40) === 0);
  return {
    verts: M, normals, focal,
    errFused: reprojError(M, normals, sub, focal),
    errSingle: reprojError(single, vertexNormals(single, TRIS, N_FACE), sub, focal),
    frameErr: frameErrors(M, normals, frames, focal),
  };
}

/**
 * Self-calibrating fusion. The camera's field of view is unknown (webcams vary, videos may be telephoto)
 * and a wrong value distorts the face (too wide -> cheeks/jaw inflated). Perspective is observable from the
 * head rotating, so we pick the FOV whose fused shape best reprojects into all frames, then drop frames that
 * still disagree (misdetections, motion blur) and fuse again.
 */
export function fuseAuto(inputs: FusionInput[], hfovGuess: number): FusionResult & { hfov: number; dropped: number } {
  const sub = inputs.filter((_, i) => i % Math.ceil(inputs.length / 48) === 0);
  const score = (h: number) => fuse(sub, h, 4).errFused;
  let lo = 15, hi = 95;
  const grid = [20, 30, 40, 50, 60, 70, 80, 90].map(h => [h, score(h)] as const);
  const bi = grid.reduce((b, g, i) => (g[1] < grid[b][1] ? i : b), 0);
  lo = grid[Math.max(0, bi - 1)][0]; hi = grid[Math.min(grid.length - 1, bi + 1)][0];
  for (let it = 0; it < 6; it++) { // golden-section refine
    const a = hi - (hi - lo) * 0.618, b = lo + (hi - lo) * 0.618;
    if (score(a) < score(b)) hi = b; else lo = a;
  }
  const hfov = (lo + hi) / 2 || hfovGuess;
  const first = fuse(inputs, hfov);
  const sorted = [...first.frameErr].sort((a, b) => a - b);
  const thr = Math.max(3, 2.5 * sorted[sorted.length >> 1]);
  const keep = inputs.filter((_, i) => first.frameErr[i] <= thr);
  const res = keep.length >= 8 && keep.length < inputs.length ? fuse(keep, hfov) : first;
  return { ...res, hfov, dropped: inputs.length - keep.length };
}
