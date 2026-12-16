// Dense multi-view shape refinement from monocular depth.
// Each keyframe gets a dense relative depth map (Depth Anything V2 small, run locally). Relative depth
// is affine in inverse depth, so per view we fit disp = a / z + b against the current mesh, convert the map
// to metric depth, and read off how far each visible vertex should move along its normal. All views are
// fused (weighted by how head-on they see the vertex) and regularised with a smoothness prior on the
// mesh graph. Eye and mouth rims stay fixed so eyeballs/teeth keep fitting.
import type { FaceFrame } from '../face/tracker';
import { applySim, mulV, transpose, vertexNormals, type Sim } from './math';
import { adjacency, boundaryLoops, type RenderMesh } from './renderMesh';

export interface DepthView { frame: FaceFrame; image: HTMLCanvasElement; quality: number; pose: Sim; mask?: { mask: Uint8Array; w: number; h: number } }
interface DepthMap { x0: number; y0: number; size: number; w: number; h: number; data: Float32Array }

type Estimator = (c: HTMLCanvasElement) => Promise<{ w: number; h: number; data: Float32Array }>;
let estimator: Promise<Estimator> | null = null;

/** Lazily loads Depth Anything V2 (small, Apache-2.0) from /models (fetched by `npm run setup`). */
export function loadDepthModel(): Promise<Estimator> {
  return (estimator ??= (async () => {
    const { pipeline, env, RawImage } = await import('@huggingface/transformers');
    env.allowRemoteModels = false; env.allowLocalModels = true; env.localModelPath = '/models/';
    const gpu = 'gpu' in navigator && !!(await (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter().catch(() => null));
    const est = await pipeline('depth-estimation', 'depth-anything-v2-small', { device: gpu ? 'webgpu' : 'wasm', dtype: 'fp32' });
    return async (c: HTMLCanvasElement) => {
      const out = await est(RawImage.fromCanvas(c)) as unknown as { predicted_depth: { dims: number[]; data: Float32Array } };
      const d = out.predicted_depth.dims;
      return { h: d[d.length - 2], w: d[d.length - 1], data: out.predicted_depth.data };
    };
  })());
}

export interface RefineStats { views: number; meanAbsMm: number; maxMm: number; fitR: number }

export async function refineWithDepth(rm: RenderMesh, views: DepthView[], focal: number, onView?: (i: number) => void, region: (i: number) => boolean = () => true): Promise<{ disp: Float32Array; stats: RefineStats }> {
  const est = await loadDepthModel();
  const n = rm.nVerts;
  // Weld duplicated seam vertices so both sides of a seam move together.
  const rep = new Int32Array(n), keyMap = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const k = `${rm.positions[i * 3].toFixed(3)},${rm.positions[i * 3 + 1].toFixed(3)},${rm.positions[i * 3 + 2].toFixed(3)}`;
    rep[i] = keyMap.get(k) ?? (keyMap.set(k, i), i);
  }
  const wIndex = Uint32Array.from(rm.index, i => rep[i]);
  const nb = adjacency(wIndex, n);
  // Fixed: eye and mouth rims (+1 ring). They are the small boundary loops inside the face atlas half.
  const fixed = new Uint8Array(n);
  for (const loop of boundaryLoops(rm.index)) {
    if (loop.length > 400 || !loop.every(i => rm.uvs[i * 2] < 0.5)) continue;
    const xs = loop.map(i => rm.positions[i * 3]);
    if (Math.max(...xs) - Math.min(...xs) > 8) continue; // the face oval, not a feature hole
    for (const v of loop) { fixed[rep[v]] = 1; for (const u of nb[rep[v]]) fixed[u] = 1; }
  }

  const maps: DepthMap[] = [];
  for (let k = 0; k < views.length; k++) {
    const v = views[k];
    const { x0, y0, size } = headCrop(rm.positions, n, v.pose, focal, v.frame);
    const c = document.createElement('canvas'); c.width = c.height = 518;
    c.getContext('2d')!.drawImage(v.image, x0, y0, size, size, 0, 0, 518, 518);
    const r = await est(c);
    maps.push({ x0, y0, size, ...r });
    onView?.(k);
  }

  const pos = rm.positions.slice();
  const total = new Float32Array(n);
  let fitR = 0;
  for (let pass = 0; pass < 2; pass++) {
    const normals = vertexNormals(pos, wIndex, n);
    const acc = new Float64Array(n), wsum = new Float64Array(n);
    fitR = 0;
    views.forEach((v, k) => {
      const m = maps[k], T = v.pose, W = v.frame.w, H = v.frame.h;
      const cam = new Float32Array(n * 3), px = new Float32Array(n * 2), facing = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        if (rep[i] !== i) continue;
        const p = applySim(T, pos.subarray(i * 3, i * 3 + 3));
        cam.set(p, i * 3);
        px[i * 2] = (focal * p[0]) / p[2] + W / 2; px[i * 2 + 1] = (focal * p[1]) / p[2] + H / 2;
        const nc = mulV(T.R, normals.subarray(i * 3, i * 3 + 3)), l = Math.hypot(p[0], p[1], p[2]);
        facing[i] = -(nc[0] * p[0] + nc[1] * p[1] + nc[2] * p[2]) / l;
      }
      // Point-splat z-buffer for occlusion.
      const G = 192, zb = new Float32Array(G * G).fill(Infinity);
      const cell = (i: number) => {
        const gx = Math.floor(((px[i * 2] - m.x0) / m.size) * G), gy = Math.floor(((px[i * 2 + 1] - m.y0) / m.size) * G);
        return gx < 0 || gy < 0 || gx >= G || gy >= G ? -1 : gy * G + gx;
      };
      for (let i = 0; i < n; i++) if (rep[i] === i && facing[i] > 0) { const c = cell(i); if (c >= 0) zb[c] = Math.min(zb[c], cam[i * 3 + 2]); }
      const visible = (i: number) => {
        const c = cell(i); if (c < 0) return false;
        let z = Infinity; const gx = c % G, gy = (c / G) | 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const xx = gx + dx, yy = gy + dy; if (xx >= 0 && yy >= 0 && xx < G && yy < G) z = Math.min(z, zb[yy * G + xx]);
        }
        return cam[i * 3 + 2] <= z + 0.4;
      };
      const sample = (i: number) => {
        const u = ((px[i * 2] - m.x0) / m.size) * m.w - 0.5, w = ((px[i * 2 + 1] - m.y0) / m.size) * m.h - 0.5;
        if (u < 1 || w < 1 || u > m.w - 2 || w > m.h - 2) return NaN;
        const x = Math.floor(u), y = Math.floor(w), fx = u - x, fy = w - y, d = m.data, W2 = m.w;
        return (d[y * W2 + x] * (1 - fx) + d[y * W2 + x + 1] * fx) * (1 - fy) + (d[(y + 1) * W2 + x] * (1 - fx) + d[(y + 1) * W2 + x + 1] * fx) * fy;
      };
      const isFg = (i: number) => {
        if (!v.mask) return true;
        const mx = Math.round((px[i * 2] / W) * v.mask.w), my = Math.round((px[i * 2 + 1] / H) * v.mask.h);
        return mx >= 0 && my >= 0 && mx < v.mask.w && my < v.mask.h && v.mask.mask[my * v.mask.w + mx] !== 0;
      };
      // Fit disp = a * (1/z) + b on reliable face vertices (trimmed least squares).
      let pts: [number, number][] = [];
      for (let i = 0; i < n; i++) if (rep[i] === i && rm.uvs[i * 2] < 0.5 && facing[i] > 0.5 && visible(i)) {
        const s = sample(i); if (Number.isFinite(s)) pts.push([1 / cam[i * 3 + 2], s]);
      }
      if (pts.length < 50) return;
      let a = 0, b = 0;
      for (let it = 0; it < 3; it++) {
        [a, b] = linfit(pts);
        const res = pts.map(([x, y]) => Math.abs(a * x + b - y));
        const thr = [...res].sort((p, q) => p - q)[Math.floor(res.length * 0.8)];
        pts = pts.filter((_, j) => res[j] <= thr);
      }
      if (!(a > 0)) return; // model disagrees about near/far: skip view
      fitR += corr(pts) / views.length;
      const Rt = transpose(T.R);
      for (let i = 0; i < n; i++) {
        if (rep[i] !== i || facing[i] < 0.2 || !visible(i) || !isFg(i)) continue;
        const s = sample(i); if (!Number.isFinite(s) || s - b <= 1e-6) continue;
        const zt = a / (s - b), zc = cam[i * 3 + 2];
        if (!(zt > 0) || Math.abs(zt - zc) > 3) continue;
        // Move along the viewing ray to the measured depth, expressed along the vertex normal.
        const dc = [cam[i * 3] * (zt / zc - 1), cam[i * 3 + 1] * (zt / zc - 1), zt - zc];
        const dh = mulV(Rt, dc).map(x => x / T.s);
        const nn = normals.subarray(i * 3, i * 3 + 3);
        const dn = dh[0] * nn[0] + dh[1] * nn[1] + dh[2] * nn[2];
        const w = facing[i] * facing[i] * v.quality;
        acc[i] += w * dn; wsum[i] += w;
      }
    });
    // Regularised solve: data term (confidence-weighted) + graph smoothness, rims fixed at 0.
    let maxW = 0; for (let i = 0; i < n; i++) maxW = Math.max(maxW, wsum[i]);
    const target = new Float32Array(n), conf = new Float32Array(n);
    for (let i = 0; i < n; i++) if (wsum[i] > 0) { target[i] = acc[i] / wsum[i]; conf[i] = wsum[i] / maxW; }
    const d = new Float32Array(n);
    const lam = 0.6;
    for (let it = 0; it < 300; it++) for (let i = 0; i < n; i++) {
      if (rep[i] !== i) continue;
      if (fixed[i]) { d[i] = 0; continue; }
      let s = 0; for (const j of nb[i]) s += d[j];
      if (!region(i)) { d[i] = 0; continue; }
      d[i] = (conf[i] * target[i] + lam * s) / (conf[i] + lam * nb[i].length + 0.02);
    }
    for (let i = 0; i < n; i++) {
      const r = rep[i], dd = Math.max(-2, Math.min(2, d[r]));
      const nn = normals.subarray(r * 3, r * 3 + 3);
      for (let c = 0; c < 3; c++) pos[i * 3 + c] += dd * nn[c];
      total[i] += dd;
    }
  }
  const disp = new Float32Array(n * 3);
  let sAbs = 0, mx = 0;
  for (let i = 0; i < n * 3; i++) disp[i] = pos[i] - rm.positions[i];
  for (let i = 0; i < n; i++) { const m = Math.hypot(disp[i * 3], disp[i * 3 + 1], disp[i * 3 + 2]); sAbs += m; mx = Math.max(mx, m); }
  return { disp, stats: { views: views.length, meanAbsMm: (sAbs / n) * 10, maxMm: mx * 10, fitR } };
}

function headCrop(P: Float32Array, n: number, T: Sim, focal: number, f: FaceFrame) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i += 3) {
    const p = applySim(T, P.subarray(i * 3, i * 3 + 3));
    const x = (focal * p[0]) / p[2] + f.w / 2, y = (focal * p[1]) / p[2] + f.h / 2;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const size = Math.max(x1 - x0, y1 - y0) * 1.15;
  return { x0: (x0 + x1) / 2 - size / 2, y0: (y0 + y1) / 2 - size / 2, size };
}
function linfit(p: [number, number][]): [number, number] {
  let sx = 0, sy = 0, sxx = 0, sxy = 0; const n = p.length;
  for (const [x, y] of p) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
  const a = (n * sxy - sx * sy) / (n * sxx - sx * sx || 1e-12);
  return [a, (sy - a * sx) / n];
}
function corr(p: [number, number][]) {
  const n = p.length; let mx = 0, my = 0; for (const [x, y] of p) { mx += x; my += y; } mx /= n; my /= n;
  let sxy = 0, sxx = 0, syy = 0; for (const [x, y] of p) { sxy += (x - mx) * (y - my); sxx += (x - mx) ** 2; syy += (y - my) ** 2; }
  return sxy / Math.sqrt(sxx * syy || 1);
}
