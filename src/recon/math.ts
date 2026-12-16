// Small dense linear algebra for reconstruction (row-major 3x3 matrices as number[9]).
export type M3 = number[];

/** Symmetric Jacobi eigen-decomposition. Returns eigenvalues and column eigenvectors (row-major n*n). */
export function jacobiEig(A0: number[], n: number): { values: number[]; vectors: number[] } {
  const A = A0.slice();
  const V: number[] = Array.from({ length: n * n }, (_, i) => (i % (n + 1) === 0 ? 1 : 0));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p * n + q] ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      const apq = A[p * n + q];
      if (Math.abs(apq) < 1e-30) continue;
      const theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = A[k * n + p], akq = A[k * n + q];
        A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = A[p * n + k], aqk = A[q * n + k];
        A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k * n + p], vkq = V[k * n + q];
        V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: Array.from({ length: n }, (_, i) => A[i * n + i]), vectors: V };
}

export interface Sim { s: number; R: M3; t: [number, number, number] }

/**
 * Weighted similarity (Horn's quaternion method): argmin Σ w |s R a_i + t - b_i|².
 * a, b: flat xyz arrays; idx selects points; w optional per-index weights (aligned with idx).
 */
export function similarity(a: ArrayLike<number>, b: ArrayLike<number>, idx: number[], w?: number[], withScale = true): Sim {
  let W = 0; const ca = [0, 0, 0], cb = [0, 0, 0];
  idx.forEach((i, k) => {
    const wi = w ? w[k] : 1; W += wi;
    for (let d = 0; d < 3; d++) { ca[d] += wi * a[i * 3 + d]; cb[d] += wi * b[i * 3 + d]; }
  });
  for (let d = 0; d < 3; d++) { ca[d] /= W; cb[d] /= W; }
  const S = new Array(9).fill(0); let va = 0;
  idx.forEach((i, k) => {
    const wi = w ? w[k] : 1;
    const x = [a[i * 3] - ca[0], a[i * 3 + 1] - ca[1], a[i * 3 + 2] - ca[2]];
    const y = [b[i * 3] - cb[0], b[i * 3 + 1] - cb[1], b[i * 3 + 2] - cb[2]];
    va += wi * (x[0] ** 2 + x[1] ** 2 + x[2] ** 2);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[r * 3 + c] += wi * x[r] * y[c];
  });
  const [Sxx, Sxy, Sxz, Syx, Syy, Syz, Szx, Szy, Szz] = S;
  const N = [
    Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx,
    Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz,
    Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy,
    Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz,
  ];
  const { values, vectors } = jacobiEig(N, 4);
  let best = 0; for (let i = 1; i < 4; i++) if (values[i] > values[best]) best = i;
  const [q0, qx, qy, qz] = [0, 1, 2, 3].map(r => vectors[r * 4 + best]);
  const R = quatToMat(q0, qx, qy, qz);
  let s = 1;
  if (withScale) {
    let num = 0;
    idx.forEach((i, k) => {
      const wi = w ? w[k] : 1;
      const x = [a[i * 3] - ca[0], a[i * 3 + 1] - ca[1], a[i * 3 + 2] - ca[2]];
      const y = [b[i * 3] - cb[0], b[i * 3 + 1] - cb[1], b[i * 3 + 2] - cb[2]];
      const rx = mulV(R, x);
      num += wi * (rx[0] * y[0] + rx[1] * y[1] + rx[2] * y[2]);
    });
    s = num / va;
  }
  const rca = mulV(R, ca);
  return { s, R, t: [cb[0] - s * rca[0], cb[1] - s * rca[1], cb[2] - s * rca[2]] };
}

export function quatToMat(w: number, x: number, y: number, z: number): M3 {
  const n = Math.hypot(w, x, y, z); w /= n; x /= n; y /= n; z /= n;
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

export const mulV = (M: M3, v: ArrayLike<number>): [number, number, number] => [
  M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
  M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
  M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
];
export const transpose = (M: M3): M3 => [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];
export function mulM(A: M3, B: M3): M3 {
  const C = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) C[r * 3 + c] += A[r * 3 + k] * B[k * 3 + c];
  return C;
}
export function solve3(A: M3, b: number[]): [number, number, number] {
  const [a, bb, c, d, e, f, g, h, i] = A;
  const det = a * (e * i - f * h) - bb * (d * i - f * g) + c * (d * h - e * g);
  const inv = [e * i - f * h, c * h - bb * i, bb * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, bb * g - a * h, a * e - bb * d].map(x => x / det);
  return mulV(inv, b);
}
export const applySim = (T: Sim, p: ArrayLike<number>): [number, number, number] => {
  const r = mulV(T.R, p);
  return [T.s * r[0] + T.t[0], T.s * r[1] + T.t[1], T.s * r[2] + T.t[2]];
};

/** Area-weighted vertex normals for an indexed triangle mesh. */
export function vertexNormals(pos: ArrayLike<number>, tris: ArrayLike<number>, nVerts: number): Float32Array {
  const n = new Float32Array(nVerts * 3);
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const k of [a, b, c]) { n[k] += nx; n[k + 1] += ny; n[k + 2] += nz; }
  }
  for (let i = 0; i < nVerts; i++) {
    const l = Math.hypot(n[i * 3], n[i * 3 + 1], n[i * 3 + 2]) || 1;
    n[i * 3] /= l; n[i * 3 + 1] /= l; n[i * 3 + 2] /= l;
  }
  return n;
}

export const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
