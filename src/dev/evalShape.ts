// Ground-truth shape evaluation for the synthetic test subject (Lee Perry-Smith scan).
// Aligns reconstructed face points to the true mesh with trimmed similarity-ICP and reports
// point-to-surface errors in the reconstruction's units (≈ cm for an average face) -> mm.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { CANON_POS, N_FACE } from '../face/canonical';
import { applySim, similarity, type Sim } from '../recon/math';

async function loadGT() {
  const gltf = await new GLTFLoader().loadAsync('/test/LeePerrySmith.glb');
  const mesh = gltf.scene.children[0] as THREE.Mesh;
  // Same normalisation as openSynthetic().
  const size = new THREE.Box3().setFromObject(mesh).getSize(new THREE.Vector3());
  mesh.scale.setScalar(24 / size.y);
  const c = new THREE.Box3().setFromObject(mesh).getCenter(new THREE.Vector3());
  mesh.position.sub(c); mesh.updateMatrixWorld(true);
  const geo = (mesh.geometry as THREE.BufferGeometry).clone().applyMatrix4(mesh.matrixWorld);
  const pos = geo.getAttribute('position'), idx = geo.getIndex()!;
  return { pos: pos.array as Float32Array, index: idx.array as ArrayLike<number> };
}

/** Uniform grid over triangles for closest-point-on-surface queries. */
function surfaceQuery(P: Float32Array, I: ArrayLike<number>, cell = 1) {
  const grid = new Map<string, number[]>();
  for (let t = 0; t < I.length; t += 3) {
    let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (let k = 0; k < 3; k++) for (let d = 0; d < 3; d++) { const v = P[I[t + k] * 3 + d]; mn[d] = Math.min(mn[d], v); mx[d] = Math.max(mx[d], v); }
    mn = mn.map(v => Math.floor(v / cell)); mx = mx.map(v => Math.floor(v / cell));
    for (let x = mn[0]; x <= mx[0]; x++) for (let y = mn[1]; y <= mx[1]; y++) for (let z = mn[2]; z <= mx[2]; z++) {
      const k = `${x},${y},${z}`; (grid.get(k) ?? grid.set(k, []).get(k)!).push(t);
    }
  }
  const tri = new THREE.Triangle(), q = new THREE.Vector3(), out = new THREE.Vector3(), best = new THREE.Vector3();
  const v = (i: number) => new THREE.Vector3(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]);
  return (p: number[]): [number[], number] => {
    q.set(p[0], p[1], p[2]);
    let bd = Infinity;
    for (let r = 0; r <= 4 && bd === Infinity; r++) {
      const cx = Math.floor(p[0] / cell), cy = Math.floor(p[1] / cell), cz = Math.floor(p[2] / cell);
      for (let x = cx - r; x <= cx + r; x++) for (let y = cy - r; y <= cy + r; y++) for (let z = cz - r; z <= cz + r; z++) {
        for (const t of grid.get(`${x},${y},${z}`) ?? []) {
          tri.set(v(I[t]), v(I[t + 1]), v(I[t + 2])); tri.closestPointToPoint(q, out);
          const d = out.distanceTo(q); if (d < bd) { bd = d; best.copy(out); }
        }
      }
    }
    return [[best.x, best.y, best.z], bd];
  };
}

function icp(src: Float32Array, n: number, closest: (p: number[]) => [number[], number], init: Sim) {
  let T = init; let err = Infinity;
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let it = 0; it < 30; it++) {
    const tgt = new Float32Array(n * 3); const d = new Float32Array(n);
    for (let i = 0; i < n; i++) { const [c, dist] = closest(applySim(T, src.subarray(i * 3, i * 3 + 3))); tgt.set(c, i * 3); d[i] = dist; }
    const thr = [...d].sort((a, b) => a - b)[Math.floor(n * 0.9)];
    const keep = idx.filter(i => d[i] <= thr);
    T = similarity(src, tgt, keep);
    err = Math.sqrt(keep.reduce((a, i) => a + d[i] ** 2, 0) / keep.length);
  }
  return { T, err };
}

export async function evalShape(points: Float32Array, n = points.length / 3) {
  const gt = await loadGT();
  const closest = surfaceQuery(gt.pos, gt.index, 1.2);
  // Init: nose tips (max z) coincide; try a few scales and keep the best fit.
  const tipOf = (P: ArrayLike<number>, m: number) => { let b = 0; for (let i = 0; i < m; i++) if (P[i * 3 + 2] > P[b * 3 + 2] && Math.abs(P[i * 3]) < 2) b = i; return [P[b * 3], P[b * 3 + 1], P[b * 3 + 2]]; };
  const gtTip = tipOf(gt.pos, gt.pos.length / 3);
  const measure = (P: Float32Array, m: number) => {
    const tip = tipOf(P, m);
    let best = { T: null as Sim | null, err: Infinity };
    for (const s of [0.6, 0.75, 0.9, 1.05]) {
      const init: Sim = { s, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [gtTip[0] - s * tip[0], gtTip[1] - s * tip[1], gtTip[2] - s * tip[2]] };
      const r = icp(P, m, closest, init); if (r.err < best.err) best = r;
    }
    const T = best.T!;
    const d = Array.from({ length: m }, (_, i) => closest(applySim(T, P.subarray(i * 3, i * 3 + 3)))[1] / T.s * 10).sort((a, b) => a - b);
    const q = (f: number) => +d[Math.floor(f * (m - 1))].toFixed(2);
    return { rmsMm: +Math.sqrt(d.reduce((a, x) => a + x * x, 0) / m).toFixed(2), medianMm: q(0.5), p90Mm: q(0.9) };
  };
  return { recon: measure(points, n), canonicalMeanFace: measure(CANON_POS, N_FACE) };
}
