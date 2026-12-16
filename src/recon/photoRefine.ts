// Photometric multi-view refinement (plane-sweep along normals with patch NCC).
// For every dense vertex we test offsets along its normal; for each offset a small tangent-plane patch is
// projected into all views that see the vertex and compared by normalised cross-correlation (robust to
// exposure differences). The offset where the views agree best is the measured surface; confident
// measurements move the mesh, weak ones (featureless skin) defer to a smoothness prior.
import type { FaceFrame } from '../face/tracker';
import { applySim, mulV, vertexNormals, type Sim } from './math';
import { adjacency, boundaryLoops, type RenderMesh } from './renderMesh';

export interface PhotoView { frame: FaceFrame; image: HTMLCanvasElement; quality: number; pose: Sim }
export interface PhotoStats { measured: number; meanAbsMm: number; maxMm: number }

function gray(img: HTMLCanvasElement) {
  const d = img.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, img.width, img.height).data;
  const g = new Float32Array(img.width * img.height);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  return { g, w: img.width, h: img.height };
}

export function refinePhotometric(rm: RenderMesh, base: Float32Array, views: PhotoView[], focal: number, region: (i: number) => boolean): { disp: Float32Array; stats: PhotoStats } {
  const n = rm.nVerts;
  const rep = new Int32Array(n), keyMap = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const k = `${base[i * 3].toFixed(3)},${base[i * 3 + 1].toFixed(3)},${base[i * 3 + 2].toFixed(3)}`;
    rep[i] = keyMap.get(k) ?? (keyMap.set(k, i), i);
  }
  const wIndex = Uint32Array.from(rm.index, i => rep[i]);
  const nb = adjacency(wIndex, n);
  const fixed = new Uint8Array(n);
  for (const loop of boundaryLoops(rm.index)) {
    if (!loop.every(i => rm.uvs[i * 2] < 0.5)) continue;
    const xs = loop.map(i => base[i * 3]);
    if (Math.max(...xs) - Math.min(...xs) > 8) continue;
    for (const v of loop) { fixed[rep[v]] = 1; for (const u of nb[rep[v]]) fixed[u] = 1; }
  }
  const imgs = views.map(v => gray(v.image));
  const pos = base.slice();
  let measured = 0;
  const PATCH = 2, H = 0.12; // 5x5 samples, 1.2 mm spacing

  for (const [range, steps] of [[0.6, 13], [0.25, 11]] as const) {
    const normals = vertexNormals(pos, wIndex, n);
    // Per-view projection, facing and point-splat visibility.
    const vis = views.map((v, k) => {
      const T = v.pose, { w: W, h: Hh } = imgs[k];
      const px = new Float32Array(n * 2), z = new Float32Array(n), facing = new Float32Array(n);
      const G = 256, zb = new Float32Array(G * G).fill(Infinity);
      for (let i = 0; i < n; i++) {
        if (rep[i] !== i) continue;
        const p = applySim(T, pos.subarray(i * 3, i * 3 + 3));
        px[i * 2] = (focal * p[0]) / p[2] + W / 2; px[i * 2 + 1] = (focal * p[1]) / p[2] + Hh / 2; z[i] = p[2];
        const nc = mulV(T.R, normals.subarray(i * 3, i * 3 + 3)), l = Math.hypot(p[0], p[1], p[2]);
        facing[i] = -(nc[0] * p[0] + nc[1] * p[1] + nc[2] * p[2]) / l;
        if (facing[i] > 0) { const c = Math.floor((px[i * 2 + 1] / Hh) * G) * G + Math.floor((px[i * 2] / W) * G); if (c >= 0 && c < G * G) zb[c] = Math.min(zb[c], z[i]); }
      }
      const visible = (i: number) => {
        if (facing[i] < 0.3) return false;
        const gx = Math.floor((px[i * 2] / W) * G), gy = Math.floor((px[i * 2 + 1] / Hh) * G);
        if (gx < 1 || gy < 1 || gx >= G - 1 || gy >= G - 1) return false;
        let m = Infinity; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) m = Math.min(m, zb[(gy + dy) * G + gx + dx]);
        return z[i] <= m + 0.3;
      };
      return { facing, visible };
    });

    const target = new Float32Array(n), conf = new Float32Array(n);
    const samples = (2 * PATCH + 1) ** 2;
    const buf = views.map(() => new Float32Array(samples));
    const scores = new Float32Array(steps);
    for (let i = 0; i < n; i++) {
      if (rep[i] !== i || fixed[i] || !region(i)) continue;
      const cand = views.map((_, k) => k).filter(k => vis[k].visible(i)).sort((a, b) => vis[b].facing[i] - vis[a].facing[i]).slice(0, 5);
      if (cand.length < 2) continue;
      const nn = normals.subarray(i * 3, i * 3 + 3);
      // Tangent frame.
      const a = Math.abs(nn[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const t1 = norm([a[1] * nn[2] - a[2] * nn[1], a[2] * nn[0] - a[0] * nn[2], a[0] * nn[1] - a[1] * nn[0]]);
      const t2 = [nn[1] * t1[2] - nn[2] * t1[1], nn[2] * t1[0] - nn[0] * t1[2], nn[0] * t1[1] - nn[1] * t1[0]];
      let best = -1, bestS = -Infinity, mean = 0;
      for (let s = 0; s < steps; s++) {
        const d = -range + (2 * range * s) / (steps - 1);
        const c = [pos[i * 3] + nn[0] * d, pos[i * 3 + 1] + nn[1] * d, pos[i * 3 + 2] + nn[2] * d];
        let ok = true;
        for (const k of cand) {
          const T = views[k].pose, im = imgs[k], b = buf[k];
          let j = 0;
          for (let u = -PATCH; u <= PATCH && ok; u++) for (let v = -PATCH; v <= PATCH; v++) {
            const q = [c[0] + (t1[0] * u + t2[0] * v) * H, c[1] + (t1[1] * u + t2[1] * v) * H, c[2] + (t1[2] * u + t2[2] * v) * H];
            const p = applySim(T, q);
            const x = (focal * p[0]) / p[2] + im.w / 2, y = (focal * p[1]) / p[2] + im.h / 2;
            if (x < 1 || y < 1 || x > im.w - 2 || y > im.h - 2) { ok = false; break; }
            b[j++] = bilinear(im.g, im.w, x, y);
          }
        }
        if (!ok) { scores[s] = -1; continue; }
        // Mean NCC of each view against the most head-on one, weighted by facing.
        let sc = 0, ws = 0;
        for (let m = 1; m < cand.length; m++) { const w = vis[cand[m]].facing[i]; sc += w * ncc(buf[cand[0]], buf[cand[m]]); ws += w; }
        scores[s] = sc / ws; mean += scores[s];
        if (scores[s] > bestS) { bestS = scores[s]; best = s; }
      }
      mean /= steps;
      if (best <= 0 || best >= steps - 1 || bestS < 0.5) continue;
      // Sub-step parabola fit.
      const y0 = scores[best - 1], y1 = scores[best], y2 = scores[best + 1];
      const off = (y0 - y2) / (2 * (y0 - 2 * y1 + y2) || 1);
      target[i] = -range + (2 * range * (best + Math.max(-0.5, Math.min(0.5, off)))) / (steps - 1);
      conf[i] = Math.max(0, bestS - mean) * bestS;
      measured++;
    }
    let maxC = 0; for (let i = 0; i < n; i++) maxC = Math.max(maxC, conf[i]);
    const d = new Float32Array(n), lam = 0.8;
    for (let it = 0; it < 300; it++) for (let i = 0; i < n; i++) {
      if (rep[i] !== i) continue;
      if (fixed[i] || !region(i)) { d[i] = 0; continue; }
      let s = 0; for (const j of nb[i]) s += d[j];
      const c = maxC ? conf[i] / maxC : 0;
      d[i] = (c * target[i] + lam * s) / (c + lam * nb[i].length + 0.05);
    }
    for (let i = 0; i < n; i++) { const r = rep[i]; for (let c = 0; c < 3; c++) pos[i * 3 + c] += d[r] * normals[r * 3 + c]; }
  }
  const disp = new Float32Array(n * 3);
  let sAbs = 0, mx = 0;
  for (let i = 0; i < n * 3; i++) disp[i] = pos[i] - base[i];
  for (let i = 0; i < n; i++) { const m = Math.hypot(disp[i * 3], disp[i * 3 + 1], disp[i * 3 + 2]); sAbs += m; mx = Math.max(mx, m); }
  return { disp, stats: { measured, meanAbsMm: (sAbs / n) * 10, maxMm: mx * 10 } };
}

const norm = (v: number[]) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
function bilinear(g: Float32Array, w: number, x: number, y: number) {
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, i = y0 * w + x0;
  return (g[i] * (1 - fx) + g[i + 1] * fx) * (1 - fy) + (g[i + w] * (1 - fx) + g[i + w + 1] * fx) * fy;
}
function ncc(a: Float32Array, b: Float32Array) {
  let ma = 0, mb = 0; const n = a.length;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; } ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return saa < 1 || sbb < 1 ? 0 : sab / Math.sqrt(saa * sbb);
}
