// Fits each 3D ear to the side photo that sees it best: slides/scales an anatomical ear outline over the
// segmentation until it covers skin and its top/back edge meets hair or background, then keeps a crop of
// that photo (exposure-matched to the face texture) to texture the ear.
import * as THREE from 'three';
import { earLift, earOutline, earPoint, type EarParams } from '../avatar/ears';
import type { HeadMesh } from './head';
import { applySim, mulV, type Sim } from './math';
import type { BakeView } from './texture';

export interface EarData {
  params: EarParams;
  image: HTMLCanvasElement | Blob;
  /** Head frame -> crop pixel: pose + focal + crop rect (in frame pixels). */
  proj: { s: number; R: number[]; t: [number, number, number]; focal: number; fw: number; fh: number; x: number; y: number; w: number; h: number };
  score: number;
}

const PROT = 28; // degrees the ear flares from the head side (anatomical average 20-35)
const GROW = 1.2; // mesh size over the fitted outline; the photo's skin mask trims it to the real ear

export function earProjector(e: EarData) {
  const P = e.proj, T: Sim = { s: P.s, R: P.R, t: P.t };
  return (q: THREE.Vector3): [number, number] => {
    const c = applySim(T, [q.x, q.y, q.z]);
    const x = (P.focal * c[0]) / c[2] + P.fw / 2, y = (P.focal * c[1]) / c[2] + P.fh / 2;
    return [(x - P.x) / P.w, 1 - (y - P.y) / P.h];
  };
}

/** `surface`: the rendered (subdivided, refined) head vertices; the ear root is attached to that surface. */
export function fitEars(head: HeadMesh, fused: Float32Array, views: BakeView[], poses: Sim[], focal: number, gains: number[][], surface: Float32Array): EarData[] {
  const s = head.radii[1] / 11;
  const V = (i: number): [number, number, number] => [fused[i * 3], fused[i * 3 + 1], fused[i * 3 + 2]];
  const out: EarData[] = [];
  for (const side of [1, -1] as const) {
    const tr = side > 0 ? 454 : 234; // face-edge landmark in front of this ear
    // The view that looks most squarely at this side of the head.
    let best = -1, bestFacing = 0.45;
    poses.forEach((T, k) => {
      const n = mulV(T.R, [side, 0, 0]), p = applySim(T, V(tr)), l = Math.hypot(...p);
      const f = -(n[0] * p[0] + n[1] * p[1] + n[2] * p[2]) / l;
      if (f > bestFacing && views[k].mask) { bestFacing = f; best = k; }
    });
    if (best < 0) continue;
    const v = views[best], T = poses[best], m = v.mask!;
    const proj = (q: THREE.Vector3) => { const c = applySim(T, [q.x, q.y, q.z]); return [(focal * c[0]) / c[2] + v.frame.w / 2, (focal * c[1]) / c[2] + v.frame.h / 2]; };
    const cls = (x: number, y: number) => {
      const mx = Math.floor((x / v.frame.w) * m.w), my = Math.floor((y / v.frame.h) * m.h);
      return mx < 0 || my < 0 || mx >= m.w || my >= m.h ? -1 : m.mask[my * m.w + mx];
    };
    const isSkin = (c: number) => c === 2 || c === 3;
    // Anatomical prior: ear centre ~2.9 cm behind and 0.4 cm above the face-edge landmark, on the head surface.
    const prior = new THREE.Vector3(...V(tr)).add(new THREE.Vector3(0, 0.4 * s, -2.9 * s));
    const ol = earOutline(32);
    const inside: [number, number, number][] = [], band: [number, number, number][] = [];
    for (const r of [0.25, 0.5, 0.75, 0.92]) for (const [u, w] of ol) inside.push([0.05 + (u - 0.05) * r, 0.02 + (w - 0.02) * r, r]);
    for (const r of [1.18, 1.35]) for (const [u, w] of ol) if (u > -0.2 && w > -0.15) band.push([0.05 + (u - 0.05) * r, 0.02 + (w - 0.02) * r, 1]);
    let fit = { score: -1, p: null as EarParams | null, inFrac: 0, bandFrac: 0 };
    for (let du = -1.6; du <= 1.6001; du += 0.4) for (let dv = -1.6; dv <= 1.6001; dv += 0.4) for (const sc of [0.85, 1, 1.15]) {
      const c = prior.clone().add(new THREE.Vector3(0, dv * s, -du * s));
      const p: EarParams = { side, center: [snapX(surface, side, c), c.y, c.z], width: 3.3 * s * sc, height: 6.0 * s * sc, protrusionDeg: PROT, scale: s };
      let si = 0, n = 0;
      for (const [u, w, r] of inside) { const c2 = cls(...(proj(earPoint(p, u, w, r)) as [number, number])); if (c2 >= 0) { n++; si += +isSkin(c2); } }
      let sb = 0, nb = 0;
      // Only hair counts as the edge: background there means the ear slid onto the head's outline (bald heads).
      for (const [u, w] of band) { const c2 = cls(...(proj(earPoint(p, u, w, 1)) as [number, number])); if (c2 >= 0) { nb++; sb += +(c2 === 1); } }
      if (n < inside.length * 0.8 || nb < 4) continue;
      const score = si / n + sb / nb - 0.15 * Math.abs(sc - 1) - 0.02 * Math.hypot(du, dv);
      const cand = { score, p, inFrac: si / n, bandFrac: sb / nb };
      if (score > fit.score) fit = cand;
    }
    // The fit locks onto the hair edge around the ear. With no such edge (bald, very short hair) neither the ear's
    // position nor its outline (alpha = skin vs hair) can be found: keep the ear painted on the head instead.
    if (fit.bandFrac < 0.6) { console.info('ear', side, 'no hair edge, kept painted', fit.bandFrac.toFixed(2)); continue; }
    // Ear hidden (long hair) or not found: keep the painted head surface instead of guessing.
    if (!fit.p || fit.inFrac < 0.6) { console.info('ear', side, 'not fitted', fit.score.toFixed(2), fit.inFrac.toFixed(2)); continue; }
    // The template outline is only approximate: grow the mesh so the real ear fits inside it, and let the photo's
    // skin mask (alpha below) cut the true outline.
    fit.p = { ...fit.p, width: fit.p.width * GROW, height: fit.p.height * GROW };
    // Crop the photo around the fitted ear (with margin), exposure-matched to the head texture.
    const pts = earOutline(32).map(([u, w]) => proj(earPoint(fit.p!, u * 1.4, w * 1.4, 1)));
    const x0 = Math.max(0, Math.floor(Math.min(...pts.map(q => q[0])))), y0 = Math.max(0, Math.floor(Math.min(...pts.map(q => q[1]))));
    const x1 = Math.min(v.frame.w, Math.ceil(Math.max(...pts.map(q => q[0])))), y1 = Math.min(v.frame.h, Math.ceil(Math.max(...pts.map(q => q[1]))));
    const cv = document.createElement('canvas'); cv.width = x1 - x0; cv.height = y1 - y0;
    const ctx = cv.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(v.image, x0, y0, cv.width, cv.height, 0, 0, cv.width, cv.height);
    const id = ctx.getImageData(0, 0, cv.width, cv.height), g = gains[best];
    for (let i = 0; i < id.data.length; i += 4) for (let ch = 0; ch < 3; ch++) id.data[i + ch] = Math.min(255, id.data[i + ch] * g[ch]);
    // Alpha = skin (bilinear over the low-res mask, so the cut edge is smooth): hair or background around the ear
    // becomes see-through instead of a painted oval.
    const skinAt = (mx: number, my: number) => { const xi = Math.min(m.w - 1, Math.max(0, mx)), yi = Math.min(m.h - 1, Math.max(0, my)); return +isSkin(m.mask[yi * m.w + xi]); };
    for (let py = 0; py < cv.height; py++) for (let px = 0; px < cv.width; px++) {
      const fx = ((x0 + px + 0.5) / v.frame.w) * m.w - 0.5, fy = ((y0 + py + 0.5) / v.frame.h) * m.h - 0.5;
      const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy;
      const k = (skinAt(ix, iy) * (1 - ax) + skinAt(ix + 1, iy) * ax) * (1 - ay) + (skinAt(ix, iy + 1) * (1 - ax) + skinAt(ix + 1, iy + 1) * ax) * ay;
      id.data[(py * cv.width + px) * 4 + 3] = Math.round(Math.min(1, Math.max(0, (k - 0.3) / 0.4)) * 255);
    }
    ctx.putImageData(id, 0, 0);
    out.push({ params: fit.p, image: cv, score: +fit.score.toFixed(3), proj: { s: T.s, R: T.R, t: T.t, focal, fw: v.frame.w, fh: v.frame.h, x: x0, y: y0, w: cv.width, h: cv.height } });
  }
  return out;
}

/** Lateral position of the rendered head surface at the height/depth of c on one side. */
function snapX(surface: Float32Array, side: number, c: THREE.Vector3) {
  let bx = c.x, bd = Infinity;
  for (let i = 0; i < surface.length; i += 3) {
    const x = surface[i]; if (x * side <= 2) continue;
    const d = (surface[i + 1] - c.y) ** 2 + (surface[i + 2] - c.z) ** 2;
    if (d < bd) { bd = d; bx = x; }
  }
  return bx;
}

/**
 * Bake views with each fitted ear blanked out of the segmentation (as background), so the texture baker doesn't
 * paint the photographed ear flat onto the skull behind the 3D ear (a pale "ghost ear" around it).
 * Only views from which that ear is visible are touched, only the part that stands off the head (the lobe and front
 * lie on it and share its texture), and only skin there: hair is scalp the 3D ear does not cover.
 */
export function maskOutEars(views: BakeView[], poses: Sim[], ears: EarData[], focal: number): BakeView[] {
  if (!ears.length) return views;
  const ol = earOutline(32);
  return views.map((v, k) => {
    if (!v.mask) return v;
    const T = poses[k], { w, h } = v.mask;
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
    const ctx = cv.getContext('2d', { willReadFrequently: true })!;
    let any = false;
    for (const e of ears) {
      const c = applySim(T, e.params.center), n = mulV(T.R, [e.params.side, 0, 0]);
      if (-(n[0] * c[0] + n[1] * c[1] + n[2] * c[2]) / Math.hypot(...c) < -0.15) continue; // ear faces away: hidden
      // Only where the ear stands off the head: the lobe/front lie on it and blend with the head texture.
      const at = (u: number, vv: number, r: number) => {
        const q = applySim(T, earPoint(e.params, u, vv, r).toArray());
        return [((focal * q[0]) / q[2] + v.frame.w / 2) / v.frame.w * w, ((focal * q[1]) / q[2] + v.frame.h / 2) / v.frame.h * h];
      };
      const cuv = (a: number, r: number) => [0.05 + (ol[a][0] - 0.05) * r, 0.02 + (ol[a][1] - 0.02) * r];
      for (let ri = 0; ri < 8; ri++) for (let a = 0; a < ol.length; a++) {
        const r0 = ri / 8, r1 = (ri + 1) / 8, a1 = (a + 1) % ol.length;
        const [mu, mv] = cuv(a, (r0 + r1) / 2);
        if (earLift(e.params, mu, mv, (r0 + r1) / 2) < 0.4 * e.params.scale) continue;
        ctx.beginPath();
        [[a, r0], [a1, r0], [a1, r1], [a, r1]].forEach(([aa, rr], j) => { const [x, y] = at(...(cuv(aa, rr) as [number, number]), rr); if (j) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
        ctx.closePath(); ctx.fill(); any = true;
      }
    }
    if (!any) return v;
    const a = ctx.getImageData(0, 0, w, h).data, mask = v.mask.mask.slice();
    for (let i = 0; i < w * h; i++) if (a[i * 4 + 3] > 0 && (mask[i] === 2 || mask[i] === 3)) mask[i] = 0; // hair stays: it is scalp
    return { ...v, mask: { mask, w, h } };
  });
}
