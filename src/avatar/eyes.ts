// Realistic eyes: refractive cornea over a recessed (photo) iris, veined sclera, lid-aware AO, wet lid rims with a
// waterline, eyelashes and caruncles that follow the head mesh's lid morphs.
// Units cm, head frame (+x person's left, +y up, +z forward). Eyeball groups look down +z.
import * as THREE from 'three';
import { EYE_L, EYE_R } from '../face/canonical';
import type { EyeRig } from '../recon/head';

/** Iris textures: pupil centre = texture centre, iris edge at radius 0.5*size*IRIS_FRACTION. */
export const IRIS_FRACTION = 0.9;
/** Pupil radius (fraction of the iris radius) inside iris textures; the shader rescales to the live pupil. */
export const PUPIL_FRACTION = 0.3;

type V2 = [number, number];
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const toLin = (c: number) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
const toSrgb = (c: number) => 255 * (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.max(0, c) ** (1 / 2.4) - 0.055);

// ------------------------------------------------------------------------------------------------ photo iris

/** Unwrap the visible iris of a near-frontal photo into a square texture; hidden/glint sectors are in-painted
 *  from mirrored visible sectors (iris structure is roughly radially symmetric), then by angular interpolation. */
export function extractIrisTexture(image: HTMLCanvasElement, lm: Float32Array, w: number, h: number, side: 'L' | 'R', size = 256): HTMLCanvasElement | null {
  if (lm.length < 478 * 3) return null;
  const eye = side === 'L' ? EYE_L : EYE_R;
  const P = (i: number): V2 => [lm[i * 3] * w, lm[i * 3 + 1] * h];
  const c = P(eye.iris[0]);
  // Landmark iris ring sits on the limbus; stay just inside it so blurred sclera doesn't leak into the edge.
  const r = 0.94 * eye.iris.slice(1).reduce((a, i) => { const p = P(i); return a + Math.hypot(p[0] - c[0], p[1] - c[1]); }, 0) / 4;
  const up = eye.upper.map(P), lo = eye.lower.map(P);
  const open = Math.hypot(up[4][0] - lo[4][0], up[4][1] - lo[4][1]);
  if (!(r >= 3.5) || open < 0.75 * r) return null;

  // Pixels around the iris.
  const x0 = Math.floor(c[0] - 1.3 * r), y0 = Math.floor(c[1] - 1.3 * r);
  const bw = Math.ceil(2.6 * r) + 2, bh = bw;
  const tmp = document.createElement('canvas'); tmp.width = bw; tmp.height = bh;
  const tctx = tmp.getContext('2d', { willReadFrequently: true })!;
  tctx.drawImage(image, x0, y0, bw, bh, 0, 0, bw, bh);
  const px = tctx.getImageData(0, 0, bw, bh).data;
  const sample = (x: number, y: number, out: number[]) => {
    const fx = Math.min(bw - 1.001, Math.max(0, x - x0)), fy = Math.min(bh - 1.001, Math.max(0, y - y0));
    const ix = Math.floor(fx), iy = Math.floor(fy), ax = fx - ix, ay = fy - iy;
    for (let k = 0; k < 3; k++) {
      const p00 = px[(iy * bw + ix) * 4 + k], p10 = px[(iy * bw + ix + 1) * 4 + k];
      const p01 = px[((iy + 1) * bw + ix) * 4 + k], p11 = px[((iy + 1) * bw + ix + 1) * 4 + k];
      out[k] = (p00 * (1 - ax) + p10 * ax) * (1 - ay) + (p01 * (1 - ax) + p11 * ax) * ay;
    }
  };

  // Visibility: inside the lid polygon, away from the (shadowing) upper lid.
  const poly = [...up, ...lo.slice(1, -1).reverse()];
  const inside = (x: number, y: number) => {
    let s = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) s = !s;
    }
    return s;
  };
  const distLine = (pts: V2[], x: number, y: number) => {
    let d = Infinity;
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[i + 1];
      const vx = bx - ax, vy = by - ay, t = Math.max(0, Math.min(1, ((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy || 1)));
      d = Math.min(d, Math.hypot(x - ax - t * vx, y - ay - t * vy));
    }
    return d;
  };

  const NR = 40, NT = 160;
  const col = new Float32Array(NR * NT * 3), lum = new Float32Array(NR * NT);
  const vis = new Uint8Array(NR * NT); // 0 hidden, 1 seen, 2 filled
  const tmpC = [0, 0, 0];
  for (let ir = 0; ir < NR; ir++) for (let it = 0; it < NT; it++) {
    const rho = (ir + 0.5) / NR, th = ((it + 0.5) / NT) * Math.PI * 2;
    const x = c[0] + Math.cos(th) * rho * r, y = c[1] + Math.sin(th) * rho * r;
    const k = ir * NT + it;
    sample(x, y, tmpC); col.set(tmpC, k * 3);
    lum[k] = 0.3 * tmpC[0] + 0.59 * tmpC[1] + 0.11 * tmpC[2];
    vis[k] = inside(x, y) && distLine(up, x, y) > 0.28 * r && distLine(lo, x, y) > 0.08 * r ? 1 : 0;
  }
  const seenL: number[] = [];
  for (let ir = Math.floor(NR * 0.35); ir < NR; ir++) for (let it = 0; it < NT; it++) if (vis[ir * NT + it]) seenL.push(lum[ir * NT + it]);
  if (seenL.length < NR * NT * 0.08) return null;
  seenL.sort((a, b) => a - b);
  const med = seenL[seenL.length >> 1];
  // Glints: near-white pixels (catchlights and their halo), dilated in image space, then dropped from the grid.
  const thr = Math.max(150, med + 0.45 * (255 - med));
  const bright = new Uint8Array(bw * bh);
  for (let i = 0; i < bw * bh; i++) bright[i] = 0.3 * px[i * 4] + 0.59 * px[i * 4 + 1] + 0.11 * px[i * 4 + 2] > thr ? 1 : 0;
  const gr = Math.max(1.5, 0.12 * r), gri = Math.ceil(gr);
  for (let ir = 0; ir < NR; ir++) for (let it = 0; it < NT; it++) {
    const k = ir * NT + it; if (!vis[k]) continue;
    const rho = (ir + 0.5) / NR, th = ((it + 0.5) / NT) * Math.PI * 2;
    const x = Math.round(c[0] + Math.cos(th) * rho * r - x0), y = Math.round(c[1] + Math.sin(th) * rho * r - y0);
    search: for (let dy = -gri; dy <= gri; dy++) for (let dx = -gri; dx <= gri; dx++) {
      const xx = x + dx, yy = y + dy;
      if (dx * dx + dy * dy > gr * gr || xx < 0 || yy < 0 || xx >= bw || yy >= bh) continue;
      if (bright[yy * bw + xx]) { vis[k] = 0; break search; }
    }
  }

  // Pupil radius from the radial luminance profile (dark pupil -> brighter iris).
  const prof: number[] = [];
  for (let ir = 0; ir < NR; ir++) {
    let s = 0, n = 0;
    for (let it = 0; it < NT; it++) if (vis[ir * NT + it]) { s += lum[ir * NT + it]; n++; }
    prof.push(n > 3 ? s / n : NaN);
  }
  const valid = (a: number, b: number) => prof.slice(Math.floor(a * NR), Math.ceil(b * NR)).filter(x => !isNaN(x));
  const inner = valid(0, 0.15), body = valid(0.55, 0.85).sort((a, b) => a - b);
  let pupil = 0.33;
  if (inner.length && body.length) {
    const Lp = Math.min(...inner), Li = body[body.length >> 1];
    if (Li - Lp > 18) {
      for (let ir = Math.floor(0.12 * NR); ir < NR; ir++) if (prof[ir] >= Lp + 0.5 * (Li - Lp)) { pupil = (ir + 0.5) / NR; break; }
      pupil = Math.min(0.6, Math.max(0.18, pupil));
    }
  }

  // In-paint hidden cells: mirrored sectors first, then angular interpolation, then neighbouring rings.
  const mirrors = (it: number) => [NT - 1 - it, (NT + NT / 2 - 1 - it) % NT, (it + NT / 2) % NT];
  for (let ir = 0; ir < NR; ir++) for (let it = 0; it < NT; it++) {
    const k = ir * NT + it; if (vis[k]) continue;
    for (const m of mirrors(it)) if (vis[ir * NT + m] === 1) { col.copyWithin(k * 3, (ir * NT + m) * 3, (ir * NT + m) * 3 + 3); vis[k] = 2; break; }
  }
  const ringHas = new Uint8Array(NR);
  for (let ir = 0; ir < NR; ir++) {
    const base = ir * NT;
    const seen = []; for (let it = 0; it < NT; it++) if (vis[base + it]) seen.push(it);
    if (!seen.length) continue;
    ringHas[ir] = 1;
    for (let it = 0; it < NT; it++) {
      if (vis[base + it]) continue;
      let a = it, b = it, da = 0, db = 0;
      while (!vis[base + a] || vis[base + a] === 3) { a = (a + NT - 1) % NT; da++; if (da > NT) break; }
      while (!vis[base + b] || vis[base + b] === 3) { b = (b + 1) % NT; db++; if (db > NT) break; }
      const t = da / (da + db || 1);
      for (let q = 0; q < 3; q++) col[(base + it) * 3 + q] = col[(base + a) * 3 + q] * (1 - t) + col[(base + b) * 3 + q] * t;
      vis[base + it] = 3;
    }
  }
  if (!ringHas.some(Boolean)) return null;
  for (let ir = 0; ir < NR; ir++) if (!ringHas[ir]) {
    let n = 1; while (!(ringHas[ir - n] || ringHas[ir + n])) n++;
    const src = ringHas[ir - n] ? ir - n : ir + n;
    col.copyWithin(ir * NT * 3, src * NT * 3, (src + 1) * NT * 3);
  }
  // Feather seams between seen and in-painted cells (box blur over cells near a seam), plus a light angular
  // smoothing of all in-painted cells.
  const sm = col.slice();
  const seen = (ir: number, it: number) => vis[Math.min(NR - 1, Math.max(0, ir)) * NT + ((it + NT) % NT)] === 1;
  for (let ir = 0; ir < NR; ir++) for (let it = 0; it < NT; it++) {
    const k = ir * NT + it, me = seen(ir, it);
    let seam = false;
    for (let a = -2; a <= 2 && !seam; a++) for (let b = -4; b <= 4; b++) if (seen(ir + a, it + b) !== me) { seam = true; break; }
    const ra = seam ? 2 : 0, rb = seam ? 4 : me ? 0 : 2;
    if (!ra && !rb) continue;
    for (let q = 0; q < 3; q++) {
      let sum = 0, n = 0;
      for (let a = -ra; a <= ra; a++) {
        const rr = ir + a; if (rr < 0 || rr >= NR) continue;
        for (let b = -rb; b <= rb; b++) { sum += col[(rr * NT + ((it + b + NT) % NT)) * 3 + q]; n++; }
      }
      sm[k * 3 + q] = sum / n;
    }
  }

  // Resample to the output square, radially remapping so the photo pupil lands on PUPIL_FRACTION.
  const out = document.createElement('canvas'); out.width = out.height = size;
  const octx = out.getContext('2d')!;
  const img = octx.createImageData(size, size);
  const half = size / 2, rIris = half * IRIS_FRACTION;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const dx = x + 0.5 - half, dy = y + 0.5 - half;
    const t = Math.hypot(dx, dy) / rIris;
    const rho = Math.min(1, t < PUPIL_FRACTION ? (t / PUPIL_FRACTION) * pupil : pupil + ((t - PUPIL_FRACTION) / (1 - PUPIL_FRACTION)) * (1 - pupil));
    let th = Math.atan2(dy, dx); if (th < 0) th += Math.PI * 2;
    const fr = Math.min(NR - 1, Math.max(0, rho * NR - 0.5)), ft = (th / (Math.PI * 2)) * NT - 0.5;
    const r0 = Math.floor(fr), r1 = Math.min(NR - 1, r0 + 1), ar = fr - r0;
    const t0 = ((Math.floor(ft) % NT) + NT) % NT, t1 = (t0 + 1) % NT, at = ft - Math.floor(ft);
    const o = (y * size + x) * 4;
    for (let q = 0; q < 3; q++) {
      const v = (sm[(r0 * NT + t0) * 3 + q] * (1 - at) + sm[(r0 * NT + t1) * 3 + q] * at) * (1 - ar)
        + (sm[(r1 * NT + t0) * 3 + q] * (1 - at) + sm[(r1 * NT + t1) * 3 + q] * at) * ar;
      img.data[o + q] = Math.min(255, v * 1.08);
    }
    img.data[o + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  return out;
}

// ------------------------------------------------------------------------------------------------ textures

function hash(x: number, y: number, s: number) {
  let h = Math.imul(x, 0x27d4eb2d) ^ Math.imul(y, 0x165667b1) ^ Math.imul(s + 1, 0x9e3779b9);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b); h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
/** Value noise, periodic in x with integer period p. */
function noise(x: number, y: number, p: number, s: number) {
  const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  const x0 = ((xi % p) + p) % p, x1 = (x0 + 1) % p;
  const a = hash(x0, yi, s), b = hash(x1, yi, s), c = hash(x0, yi + 1, s), d = hash(x1, yi + 1, s);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function rng(seed: number) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

/** Iris texture: photo colours (if any) carrying procedural stroma detail (fibres, collarette, crypts, furrows). */
function paintIris(base: [number, number, number], photo: HTMLCanvasElement | null, seed: number, N = 512) {
  const cv = document.createElement('canvas'); cv.width = cv.height = N;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  let ph: Uint8ClampedArray | null = null;
  if (photo) { ctx.imageSmoothingQuality = 'high'; ctx.drawImage(photo, 0, 0, N, N); ph = ctx.getImageData(0, 0, N, N).data; }
  const img = ctx.createImageData(N, N);
  const bl = base.map(toLin);
  const warm = [bl[0] * 1.3 + 0.02, bl[1] * 1.05 + 0.01, bl[2] * 0.7];
  const half = N / 2, rI = half * IRIS_FRACTION;
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const dx = x + 0.5 - half, dy = y + 0.5 - half;
    const t = Math.hypot(dx, dy) / rI;
    let a = Math.atan2(dy, dx) / (Math.PI * 2); if (a < 0) a += 1;
    const r = Math.min(1.08, Math.max(0, (t - PUPIL_FRACTION) / (1 - PUPIL_FRACTION)));
    const warp = (noise(a * 10, r * 2.5, 10, seed + 1) - 0.5) * 0.9;
    const f1 = noise(a * 150 + warp * 3, r * 3.2, 150, seed + 2);
    const f2 = noise(a * 300 + warp * 5, r * 6, 300, seed + 3);
    const fib = (f1 - 0.5) * 1.0 + (f2 - 0.5) * 0.6;
    const collar = 0.3 + (noise(a * 14, 0.5, 14, seed + 4) - 0.5) * 0.12;
    const ridge = Math.exp(-(((r - collar) / 0.04) ** 2));
    const crypt = r > collar && r < 0.85 ? smooth(0.6, 0.8, noise(a * 34, r * 7, 34, seed + 5)) * (1 - smooth(0.65, 0.85, r)) : 0;
    let furrow = 0;
    for (const rr of [0.66, 0.79, 0.9]) furrow += Math.exp(-(((r - rr - 0.03 * (noise(a * 8, rr * 10, 8, seed + 6) - 0.5)) / 0.013) ** 2)) * smooth(0.4, 0.62, noise(a * 22, rr * 13, 22, seed + 7));
    const m = (1 + fib * 0.62) * (1 + 0.4 * ridge) * (1 - 0.55 * crypt) * (1 - 0.3 * furrow);
    const o = (y * N + x) * 4;
    let rgb: number[];
    if (ph) {
      rgb = [toLin(ph[o]), toLin(ph[o + 1]), toLin(ph[o + 2])].map(v => v * (1 + (m - 1) * 0.75) * (1 - 0.25 * smooth(0.85, 1.02, r)));
    } else {
      const zone = smooth(collar + 0.05, collar - 0.05, r);
      const body = 0.92 + 0.28 * smooth(0.3, 0.6, r) * (1 - smooth(0.6, 0.95, r));
      rgb = bl.map((v, k) => (v + (warm[k] - v) * 0.4 * zone) * body * m * (1 - 0.7 * smooth(0.78, 1.0, r)));
    }
    const ruff = smooth(0.06, 0.0, r);
    rgb = rgb.map((v, k) => v * (1 - ruff) + [0.03, 0.02, 0.015][k] * ruff);
    if (t < PUPIL_FRACTION) rgb = [0.008, 0.008, 0.01];
    img.data[o] = toSrgb(rgb[0]); img.data[o + 1] = toSrgb(rgb[1]); img.data[o + 2] = toSrgb(rgb[2]); img.data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

/** Multiplicative sclera map in (azimuth about +z, polar angle from the cornea) coordinates: conjunctival
 *  vessels running from the equator toward the limbus, densest at the visible nasal/temporal corners. */
function paintVeins(seed: number) {
  const W = 1024, H = 512, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
  const rnd = rng(seed);
  ctx.lineCap = 'round';
  // Soft blotchy redness near the periphery.
  for (let i = 0; i < 40; i++) {
    const x = rnd() * W, y = H * (0.3 + rnd() * 0.3), rr = 20 + rnd() * 50;
    const g = ctx.createRadialGradient(x, y, 0, x, y, rr);
    g.addColorStop(0, 'rgba(220,120,110,0.10)'); g.addColorStop(1, 'rgba(220,120,110,0)');
    for (const ox of [-W, 0, W]) { ctx.fillStyle = g; ctx.save(); ctx.translate(ox, 0); ctx.fillRect(x - rr, y - rr, 2 * rr, 2 * rr); ctx.restore(); }
  }
  const vessel = (x: number, y: number, wd: number, al: number, dir: number, depth: number) => {
    const yEnd = H * (0.17 + rnd() * 0.08);
    while (y > yEnd && wd > 0.25) {
      const nx = x + Math.sin(dir) * 6, ny = y - Math.cos(dir) * 6;
      const fade = smooth(yEnd, yEnd + H * 0.15, ny);
      ctx.strokeStyle = `rgba(${150 + rnd() * 40 | 0},${30 + rnd() * 25 | 0},${35 + rnd() * 20 | 0},${al * fade})`;
      ctx.lineWidth = wd;
      for (const ox of [-W, 0, W]) { ctx.beginPath(); ctx.moveTo(x + ox, y); ctx.lineTo(nx + ox, ny); ctx.stroke(); }
      x = nx; y = ny; dir += (rnd() - 0.5) * 0.55; dir *= 0.97; wd *= 0.985;
      if (depth < 3 && rnd() < 0.07) vessel(x, y, wd * 0.6, al * 0.8, dir + (rnd() < 0.5 ? -1 : 1) * (0.5 + rnd() * 0.6), depth + 1);
    }
  };
  for (let i = 0; i < 55; i++) {
    const corner = rnd() < 0.8;
    const phi = corner ? (rnd() < 0.5 ? 0 : 0.5) + (rnd() + rnd() + rnd() - 1.5) * 0.09 : rnd();
    vessel(((phi % 1) + 1) % 1 * W, H * (0.5 + rnd() * 0.12), 0.8 + rnd() * 1.6, 0.12 + rnd() * 0.22, (rnd() - 0.5) * 0.5, 0);
  }
  return cv;
}

/** Tiny HDR-ish studio environment (scaled up by envMapIntensity) whose softboxes match AvatarView's lights;
 *  it is what the wet cornea reflects as catchlights. */
function paintEnv() {
  const W = 512, H = 256, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d')!;
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, '#16161a'); g.addColorStop(0.5, '#0b0a0a'); g.addColorStop(1, '#050404');
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  const box = (dir: [number, number, number], wPx: number, hPx: number, color: string) => {
    const [x, y, z] = dir, l = Math.hypot(x, y, z);
    const u = Math.atan2(z / l, x / l) / (Math.PI * 2) + 0.5, v = Math.asin(y / l) / Math.PI + 0.5;
    const cx = u * W, cy = (1 - v) * H;
    ctx.fillStyle = color;
    for (let g = 4; g >= 0; g--) { // soft-edged rounded panel
      ctx.globalAlpha = g ? 0.18 : 1;
      ctx.beginPath(); ctx.roundRect(cx - wPx / 2 - g, cy - hPx / 2 - g, wPx + 2 * g, hPx + 2 * g, 4 + g); ctx.fill();
    }
    ctx.globalAlpha = 1;
  };
  box([25, 30, 60], 22, 20, '#fffaf0'); // key softbox
  box([-40, 5, 30], 8, 14, '#707070'); // fill
  const t = new THREE.CanvasTexture(cv);
  t.mapping = THREE.EquirectangularReflectionMapping; t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ------------------------------------------------------------------------------------------------ eyeball

const NB = 24; // lid aperture samples across the eye opening

const EYE_FRAG_PARS = /* glsl */`
uniform sampler2D uIrisMap; uniform sampler2D uVeinMap;
uniform vec3 uCamObj; uniform float uR; uniform float uIris; uniform float uLimbus;
uniform float uZc; uniform float uRc; uniform float uZi; uniform float uPupil;
uniform vec3 uSclera; uniform vec2 uLid[${NB}]; uniform vec2 uLidAz; uniform float uInnerAtMin;
uniform mat3 normalMatrix;
varying vec3 vObj; varying vec3 vHeadDir;
`;

const EYE_FRAG_MAIN = /* glsl */`
  vec3 eP = vObj / uR;
  vec3 eD = normalize(eP);
  vec3 eV = normalize(vObj - uCamObj);
  float eRho = length(eD.xy);
  float eCw = eD.z > 0.0 ? smoothstep(uLimbus + 0.02, uLimbus - 0.03, eRho) : 0.0;
  // Virtual (optical) cornea: a sphere through the limbus ring; refract the view ray onto the iris plane.
  float eB = uZc * eD.z, eDisc = eB * eB - (uZc * uZc - uRc * uRc);
  vec3 eSurf = eD * max(1.0, eDisc > 0.0 ? eB + sqrt(eDisc) : 1.0);
  vec3 eNc = normalize(eSurf - vec3(0.0, 0.0, uZc));
  vec3 eRd = refract(eV, eNc, 1.0 / 1.376);
  float eT = (uZi - eSurf.z) / min(eRd.z, -1e-3);
  vec2 eQ = (eSurf.xy + eT * eRd.xy) / uIris;
  float eQr = length(eQ);
  float eTr = eQr < uPupil ? eQr / uPupil * ${PUPIL_FRACTION.toFixed(3)} : ${PUPIL_FRACTION.toFixed(3)} + (eQr - uPupil) / (1.0 - uPupil) * ${(1 - PUPIL_FRACTION).toFixed(3)};
  vec2 eUv = 0.5 + 0.5 * ${IRIS_FRACTION.toFixed(3)} * eTr * eQ / max(eQr, 1e-4);
  vec3 eIrisC = texture2D(uIrisMap, eUv).rgb;
  eIrisC = mix(eIrisC, vec3(0.003), smoothstep(uPupil + 0.012, uPupil - 0.02, eQr));
  // The photo iris already carries the capture's shading; relit it renders near-black. Lift it back to the photo's tone.
  eIrisC *= 1.6 * (1.0 - 0.25 * smoothstep(0.86, 1.0, eQr));
  // Sclera: vessels (azimuth seam handled by picking the continuous parametrisation), periphery tint.
  float ePolar = acos(clamp(eD.z, -1.0, 1.0));
  float ePhi = atan(eD.y, eD.x) * 0.15915494;
  float eU1 = fract(ePhi), eU2 = fract(ePhi + 0.5) - 0.5;
  float eU = fwidth(eU1) < fwidth(eU2) - 1e-3 ? eU1 : eU2;
  vec3 eVein = texture2D(uVeinMap, vec2(eU, 1.0 - ePolar * 0.31830989)).rgb;
  vec3 eScl = uSclera * eVein * mix(vec3(1.0), vec3(0.97, 0.86, 0.80), smoothstep(0.75, 1.6, ePolar));
  // Head-space lid aperture: AO under the lids and pink corner tissue (plica).
  vec3 eH = normalize(vHeadDir);
  float eAz = atan(eH.x, eH.z), eEl = atan(eH.y, length(eH.xz));
  float eF = clamp((eAz - uLidAz.x) / (uLidAz.y - uLidAz.x), 0.0, 1.0);
  float eFi = eF * float(${NB - 1});
  int eI0 = int(floor(eFi)); int eI1 = min(eI0 + 1, ${NB - 1});
  vec2 eLid = mix(uLid[eI0], uLid[eI1], eFi - float(eI0));
  float eFin = uInnerAtMin > 0.5 ? eF : 1.0 - eF;
  eScl *= mix(vec3(1.0, 0.84, 0.8), vec3(1.0), smoothstep(0.0, 0.1, eFin));
  eScl *= mix(vec3(0.97, 0.9, 0.88), vec3(1.0), smoothstep(0.0, 0.08, 1.0 - eFin));
  eScl = mix(eScl * vec3(0.8, 0.82, 0.86), eScl, smoothstep(uLimbus, uLimbus + 0.14, eRho));
  // Lid/corner occlusion. Kept moderate: in narrow eyes every visible bit of sclera is near a lid or corner, and
  // strong AO turned the whole eye black from the side.
  float eAO = mix(0.4, 1.0, smoothstep(-0.03, 0.34, eLid.x - eEl)) * mix(0.75, 1.0, smoothstep(-0.02, 0.1, eEl - eLid.y));
  eAO *= mix(0.75, 1.0, smoothstep(0.0, 0.12, eFin)) * mix(0.72, 1.0, smoothstep(0.0, 0.16, 1.0 - eFin));
  vec3 eBehind = mix(eScl * vec3(0.55, 0.57, 0.62), eScl, smoothstep(1.0, 1.18, eQr));
  diffuseColor.rgb = mix(eScl, mix(eBehind, eIrisC, smoothstep(1.03, 0.98, eQr)), eCw);
`;

/** Eyeball shape in units of its radius: sphere + corneal cap through the limbus ring. */
function eyeProfile(rig: EyeRig) {
  const I = Math.min(0.53, Math.max(0.4, rig.irisRadius / rig.radius));
  const L = I * 1.04, zL = Math.sqrt(1 - L * L);
  const cornea = (h: number) => { const zc = ((1 + h) ** 2 - 1) / (2 * (1 + h - zL)); return { zc, rc: 1 + h - zc }; };
  const geoC = cornea(0.015), optC = cornea(0.085); // near-flush geometric bulge (stays behind the lids), full optical one
  /** Surface radius along unit direction d (eye frame). */
  const surf = (d: THREE.Vector3) => {
    const b = geoC.zc * d.z, disc = b * b - (geoC.zc ** 2 - geoC.rc ** 2);
    const t = d.z > 0 && disc > 0 ? b + Math.sqrt(disc) : 0;
    return 0.5 * (1 + t + Math.sqrt((1 - t) ** 2 + 0.02 ** 2)); // smooth max(1, t)
  };
  return { I, L, zL, geoC, optC, surf };
}

function makeEyeball(rig: EyeRig, irisTex: THREE.Texture, veinTex: THREE.Texture, env: THREE.Texture, sclera: number[]) {
  const R = rig.radius;
  const { I, L, zL, optC, surf } = eyeProfile(rig);

  const geo = new THREE.SphereGeometry(R, 128, 96);
  geo.rotateX(Math.PI / 2); // pole -> +z
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const d = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    d.fromBufferAttribute(pos, i).normalize();
    const r = surf(d);
    pos.setXYZ(i, d.x * r * R, d.y * r * R, d.z * r * R);
  }
  geo.computeVertexNormals();

  const u = {
    uIrisMap: { value: irisTex }, uVeinMap: { value: veinTex },
    uCamObj: { value: new THREE.Vector3(0, 0, 100) }, uR: { value: R }, uIris: { value: I }, uLimbus: { value: L },
    uZc: { value: optC.zc }, uRc: { value: optC.rc }, uZi: { value: zL - 0.035 }, uPupil: { value: 0.34 },
    // Sampled sclera is the brightest visible white; most of it sits in lid shadow, so tone it down a little.
    uSclera: { value: new THREE.Color().setRGB(sclera[0] / 255, sclera[1] / 255, sclera[2] / 255, THREE.SRGBColorSpace).multiplyScalar(0.65) },
    uLid: { value: Array.from({ length: NB }, () => new THREE.Vector2(1, -1)) }, uLidAz: { value: new THREE.Vector2(-1, 1) },
    uInnerAtMin: { value: 0 }, uHeadFromWorld: { value: new THREE.Matrix4() }, uEyeC: { value: new THREE.Vector3(...rig.center) },
  };
  const mat = new THREE.MeshPhysicalMaterial({ roughness: 0.42, clearcoat: 1, clearcoatRoughness: 0.03, envMap: env, envMapIntensity: 13, ior: 1.376 });
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = 'uniform mat4 uHeadFromWorld; uniform vec3 uEyeC; varying vec3 vObj; varying vec3 vHeadDir;\n' + sh.vertexShader.replace('#include <begin_vertex>',
      '#include <begin_vertex>\n vObj = transformed; vHeadDir = (uHeadFromWorld * (modelMatrix * vec4(transformed, 1.0))).xyz - uEyeC;');
    sh.fragmentShader = EYE_FRAG_PARS + sh.fragmentShader
      .replace('#include <map_fragment>', EYE_FRAG_MAIN)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\n roughnessFactor = mix(0.42, 0.95, eCw);')
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\n normal = normalize(mix(normal, normalize(normalMatrix * vec3(0.0, 0.0, 1.0)), eCw));')
      .replace('#include <clearcoat_normal_fragment_begin>', '#include <clearcoat_normal_fragment_begin>\n clearcoatNormal = normalize(mix(clearcoatNormal, normalize(normalMatrix * eNc), eCw));')
      .replace('#include <lights_fragment_maps>', '#include <lights_fragment_maps>\n iblIrradiance = vec3(0.0); radiance *= 0.06;')
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>
        reflectedLight.directDiffuse *= eAO; reflectedLight.indirectDiffuse *= eAO;
        float eAOs = mix(eAO, 1.0, 0.4);
        reflectedLight.directSpecular *= eAOs; reflectedLight.indirectSpecular *= eAOs;
        clearcoatSpecularDirect *= eAOs; clearcoatSpecularIndirect *= eAOs;`);
  };
  const mesh = new THREE.Mesh(geo, mat);
  return { mesh, u };
}

// ------------------------------------------------------------------------------------------------ lids

export interface EyesInput {
  rigL: EyeRig; rigR: EyeRig;
  irisL?: HTMLCanvasElement | null; irisR?: HTMLCanvasElement | null;
  irisColor: [number, number, number]; scleraColor: [number, number, number];
  scale: number;
  positions: Float32Array; uvs: Float32Array; morphs: Float32Array[];
  loopL: number[]; loopR: number[];
  headTexture: THREE.Texture;
}
export interface EyesBuild {
  eyeL: THREE.Group; eyeR: THREE.Group;
  static: THREE.Object3D;
  morphMeshes: THREE.Mesh[];
  dispose(): void;
}

type V3 = THREE.Vector3;
/** Generated vertex attached to a point on the lid loop: deforms as v' = C + Q(v-C) + b*(A' - C - Q(A-C)), Q
 *  rotating the anchor's direction from the eye centre to its morphed direction. b=1: rides rigidly with the lid
 *  (lashes); b=0: swings about the eyeball centre (rim edge tucked onto the ball). `spin` exaggerates Q (lashes
 *  flip down further than the lid itself rotates when it closes). */
interface Attach { i0: number; i1: number; t: number; b: number; spin?: number }

interface Lid {
  C: V3; R: number; rig: EyeRig;
  loop: number[]; P: V3[]; U: V3[]; Tin: V3[];
  upper: number[]; lower: number[]; // loop positions from inner to outer corner (inclusive)
  wl: number[]; // 0 upper .. 1 lower, per loop position
  inner: number[]; // 1 at the inner canthus .. 0 away from it
  innerAtMin: boolean;
}

function analyseLid(loop: number[], rig: EyeRig, positions: Float32Array): Lid {
  const C = new THREE.Vector3(...rig.center);
  const P = loop.map(i => new THREE.Vector3().fromArray(positions, i * 3));
  const U = P.map(p => p.clone().sub(C).normalize());
  const O = P.reduce((a, p) => a.add(p), new THREE.Vector3()).divideScalar(P.length);
  const Tin = P.map((p, j) => { const v = O.clone().sub(p); return v.addScaledVector(U[j], -v.dot(U[j])).normalize(); });
  const az = U.map(u => Math.atan2(u.x, u.z));
  let jMin = 0, jMax = 0;
  az.forEach((a, j) => { if (a < az[jMin]) jMin = j; if (a > az[jMax]) jMax = j; });
  const innerAtMin = Math.abs(P[jMin].x) < Math.abs(P[jMax].x);
  const jIn = innerAtMin ? jMin : jMax, jOut = innerAtMin ? jMax : jMin;
  const M = loop.length;
  const walk = (step: number) => { const out = [jIn]; let j = jIn; while (j !== jOut) { j = (j + step + M) % M; out.push(j); } return out; };
  const a = walk(1), b = walk(-1);
  const meanY = (ch: number[]) => ch.reduce((s, j) => s + P[j].y, 0) / ch.length;
  const [upper, lower] = meanY(a) > meanY(b) ? [a, b] : [b, a];
  const wl = new Array(M).fill(0.5), inner = new Array(M).fill(0);
  for (const [ch, sgn] of [[upper, -1], [lower, 1]] as const) ch.forEach((j, k) => {
    const s = k / (ch.length - 1);
    wl[j] = 0.5 + sgn * 0.5 * smooth(0, 0.14, Math.min(s, 1 - s));
    inner[j] = 1 - smooth(0.04, 0.2, s);
  });
  return { C, R: rig.radius, rig, loop, P, U, Tin, upper, lower, wl, inner, innerAtMin };
}

/** Geometry whose morph targets (SHAPES order) re-derive the attached vertices from the morphed lid loop. */
function attachedGeometry(geo: THREE.BufferGeometry, att: Attach[], lid: Lid, morphs: Float32Array[]) {
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const { C, loop, P } = lid;
  const A = new THREE.Vector3(), A2 = new THREE.Vector3(), dA = new THREE.Vector3(), q = new THREE.Quaternion(), qi = new THREE.Quaternion();
  const u0 = new THREE.Vector3(), u1 = new THREE.Vector3(), v = new THREE.Vector3(), w = new THREE.Vector3();
  const dl = (m: Float32Array, j: number) => new THREE.Vector3(m[loop[j] * 3], m[loop[j] * 3 + 1], m[loop[j] * 3 + 2]);
  geo.morphAttributes.position = morphs.map(m => {
    const out = new Float32Array(pos.count * 3);
    if (!loop.some(i => Math.abs(m[i * 3]) + Math.abs(m[i * 3 + 1]) + Math.abs(m[i * 3 + 2]) > 1e-6)) return new THREE.BufferAttribute(out, 3);
    const D = loop.map((_, j) => dl(m, j));
    for (let k = 0; k < pos.count; k++) {
      const { i0, i1, t, b, spin } = att[k];
      A.lerpVectors(P[i0], P[i1], t); dA.lerpVectors(D[i0], D[i1], t); A2.copy(A).add(dA);
      u0.copy(A).sub(C).normalize(); u1.copy(A2).sub(C).normalize();
      q.setFromUnitVectors(u0, u1);
      if (spin) q.slerp(qi, -spin); // q^(1+spin)
      v.fromBufferAttribute(pos, k);
      w.copy(A).sub(C).applyQuaternion(q).add(C); // where the rest anchor swings to
      const res = A2.clone().sub(w).multiplyScalar(b);
      v.sub(C).applyQuaternion(q).add(C).add(res);
      out[k * 3] = v.x - pos.getX(k); out[k * 3 + 1] = v.y - pos.getY(k); out[k * 3 + 2] = v.z - pos.getZ(k);
    }
    return new THREE.BufferAttribute(out, 3);
  });
  geo.morphTargetsRelative = true;
  return geo;
}

/** Where the lid margin at loop position j meets the eyeball: straight behind it (-z, head frame), shifted `ov`
 *  into the opening, on the rest-gaze eyeball surface (just under it). */
function tuckPoint(lid: Lid, j: number, ov: number, out: V3) {
  const R1 = lid.R * 0.99, surf = eyeProfile(lid.rig).surf;
  const rel = lid.P[j].clone().sub(lid.C);
  let x = rel.x + lid.Tin[j].x * ov, y = rel.y + lid.Tin[j].y * ov;
  const l = Math.hypot(x, y), lMax = R1 * 0.95;
  if (l > lMax) { x *= lMax / l; y *= lMax / l; }
  out.set(x, y, Math.sqrt(R1 * R1 - x * x - y * y));
  return out.multiplyScalar(surf(out.clone().normalize())).add(lid.C);
}

/** Inner lid rim: from the skin hole edge straight back (along -z, so it reads edge-on from the front) onto the
 *  eyeball, tucking just under its surface. Coloured by distance from the skin edge: skin -> lid margin (lower:
 *  wet pink waterline + tear meniscus; upper: shadowed lash line) -> dark deep fold. */
function buildRim(lid: Lid, uvs: Float32Array, s: number) {
  const { P, U, Tin, wl, loop } = lid;
  const M = loop.length, TS = [0, 0.08, 0.17, 0.28, 0.42, 0.6, 0.8, 1];
  const K = TS.length;
  const pos: number[] = [], uv: number[] = [], col: number[] = [], att: Attach[] = [], idx: number[] = [];
  // Colour multipliers on the skin texture vs distance from the edge (cm, scaled by s).
  const upK: [number, number[]][] = [[0, [1, 1, 1]], [0.008, [0.5, 0.42, 0.4]], [0.02, [0.24, 0.17, 0.16]], [0.1, [0.26, 0.16, 0.15]]];
  const loK: [number, number[]][] = [[0, [0.95, 0.95, 0.95]], [0.012, [0.86, 0.66, 0.62]], [0.03, [0.85, 0.52, 0.5]], [0.05, [0.95, 0.62, 0.6]], [0.075, [0.5, 0.3, 0.29]], [0.18, [0.34, 0.2, 0.19]]];
  const ramp = (keys: [number, number[]][], x: number) => {
    let k = 1; while (k < keys.length - 1 && keys[k][0] * s < x) k++;
    const [x0, c0] = keys[k - 1], [x1, c1] = keys[k];
    const t = Math.min(1, Math.max(0, (x - x0 * s) / ((x1 - x0) * s)));
    return c0.map((v, i) => v + (c1[i] - v) * t);
  };
  const b1 = new THREE.Vector3(), b2 = new THREE.Vector3(), p = new THREE.Vector3(), prev = new THREE.Vector3();
  for (let j = 0; j < M; j++) {
    const ov = (0.025 + 0.025 * wl[j]) * s; // how far the margin reaches over the eyeball (screen space)
    tuckPoint(lid, j, ov, b2);
    b1.copy(P[j]).lerp(b2, 0.3).addScaledVector(Tin[j], ov * 0.5).addScaledVector(U[j], 0.01 * s);
    let dist = 0;
    for (let k = 0; k < K; k++) {
      const t = TS[k];
      p.copy(P[j]).multiplyScalar((1 - t) ** 2).addScaledVector(b1, 2 * t * (1 - t)).addScaledVector(b2, t * t);
      if (k) dist += p.distanceTo(prev);
      prev.copy(p);
      pos.push(p.x, p.y, p.z);
      uv.push(uvs[loop[j] * 2], uvs[loop[j] * 2 + 1]);
      const deep = 1 - 0.55 * smooth(0.03 * s, 0.2 * s, dist);
      const cu = ramp(upK, dist), cl = ramp(loK, dist), pink = [0.85 * deep, 0.5 * deep, 0.48 * deep];
      const ki = lid.inner[j] * smooth(0.005 * s, 0.03 * s, dist); // inner canthus: caruncle-pink fold, not a dark hole
      for (let c = 0; c < 3; c++) col.push((cu[c] * (1 - wl[j]) + cl[c] * wl[j]) * (1 - ki) + pink[c] * ki);
      att.push({ i0: j, i1: j, t: 0, b: 1 - t });
    }
  }
  for (let j = 0; j < M; j++) {
    const j2 = (j + 1) % M;
    for (let k = 0; k + 1 < K; k++) {
      const a = j * K + k, b = j2 * K + k;
      idx.push(a, b, b + 1, a, b + 1, a + 1);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return { geo, att };
}

/** Eyelashes as thin tapered curved ribbons rooted on the lid margin. */
function buildLashes(lid: Lid, s: number, seed: number) {
  const { C, P, Tin } = lid;
  const rnd = rng(seed);
  const pos: number[] = [], col: number[] = [], att: Attach[] = [], idx: number[] = [];
  const SEG = 7;
  const chainLen = (ch: number[]) => { const c = [0]; for (let k = 1; k < ch.length; k++) c.push(c[k - 1] + P[ch[k]].distanceTo(P[ch[k - 1]])); return c; };
  const add = (ch: number[], lower: boolean, count: number) => {
    const cl = chainLen(ch), total = cl[cl.length - 1];
    // Density along the lid (inner -> outer): sparse near the inner corner, densest in the outer half.
    const dens = (x: number) => lower ? 0.15 + smooth(0.2, 0.5, x) * (1 - 0.6 * smooth(0.85, 1, x)) : 0.2 + smooth(0.05, 0.4, x) * (0.9 + 0.4 * x) * (1 - 0.7 * smooth(0.9, 1, x));
    const cdf = [0]; const NS = 200;
    for (let i = 1; i <= NS; i++) cdf.push(cdf[i - 1] + dens(i / NS));
    for (let n = 0; n < count; n++) {
      const target = ((n + rnd()) / count) * cdf[NS];
      let i = 1; while (cdf[i] < target) i++;
      const x = Math.min(0.985, Math.max(0.03, (i - 1 + (target - cdf[i - 1]) / (cdf[i] - cdf[i - 1])) / NS));
      const sl = x * total; let k = 1; while (k < cl.length - 1 && cl[k] < sl) k++;
      const t = (sl - cl[k - 1]) / (cl[k] - cl[k - 1] || 1);
      const j0 = ch[k - 1], j1 = ch[k];
      const A = new THREE.Vector3().lerpVectors(P[j0], P[j1], t);
      const u = A.clone().sub(C).normalize();
      const tin = new THREE.Vector3().lerpVectors(Tin[j0], Tin[j1], t); tin.addScaledVector(u, -tin.dot(u)).normalize();
      const away = tin.clone().negate();
      const tang = P[j1].clone().sub(P[j0]); tang.addScaledVector(u, -tang.dot(u)).normalize();
      const len = (lower ? 0.22 * (0.6 + 0.4 * smooth(0.2, 0.6, x)) : 0.62 * (0.45 + 0.55 * smooth(0, 0.55, x)) * (1 - 0.3 * smooth(0.88, 1, x))) * s * (0.7 + 0.45 * rnd());
      const lift = (rnd() - 0.5) * 0.3;
      const fwd = lower ? [0.75 - lift, -0.2] : [0.95, -0.55 + lift], up = lower ? [0.25 + lift, 0.3] : [0.1, 0.75 - lift];
      const splay = (x - 0.35) * (lower ? 0.6 : 0.55) + (rnd() - 0.5) * 0.3;
      const jit = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).multiplyScalar(lower ? 0.18 : 0.15);
      const root = A.clone().addScaledVector(u, 0.008 * s).addScaledVector(away, (lower ? 0.012 : 0.016) * s + rnd() * 0.012 * s);
      const width = (lower ? 0.007 : 0.009) * s * (0.8 + 0.4 * rnd());
      const base = pos.length / 3;
      for (let q = 0; q <= SEG; q++) {
        const tt = q / SEG;
        const c = root.clone()
          .addScaledVector(u, len * (fwd[0] * tt + fwd[1] * tt * tt))
          .addScaledVector(away, len * (up[0] * tt + up[1] * tt * tt))
          .addScaledVector(tang, len * splay * tt)
          .addScaledVector(jit, len * tt * tt);
        const hw = width * 0.5 * (1 - 0.85 * tt);
        for (const sg of [-1, 1]) {
          const v = c.clone().addScaledVector(tang, sg * hw);
          pos.push(v.x, v.y, v.z);
          col.push(0.03 + 0.04 * tt, 0.024 + 0.03 * tt, 0.02 + 0.025 * tt, 1 - 0.7 * tt * tt);
          att.push({ i0: j0, i1: j1, t, b: 1, spin: lower ? 0 : 1.2 });
        }
        if (q < SEG) { const a = base + q * 2; idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
      }
    }
  };
  add(lid.upper, false, 150);
  add(lid.lower, true, 28);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 4));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  return { geo, att };
}

/** Caruncle: small wet pink mound filling the inner canthus. */
function buildCaruncle(lid: Lid, s: number) {
  const j = lid.upper[0];
  const A = lid.P[j], u = lid.U[j], tin = lid.Tin[j];
  const upV = new THREE.Vector3(0, 1, 0); upV.addScaledVector(u, -upV.dot(u)).addScaledVector(tin, -upV.dot(tin)).normalize();
  // Seated in the inner-canthus wedge, halfway down the rim wall between the corner and the eyeball.
  const centre = A.clone().lerp(tuckPoint(lid, j, 0.06 * s, new THREE.Vector3()), 0.5).addScaledVector(tin, 0.05 * s);
  const geo = new THREE.SphereGeometry(1, 24, 16);
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const col: number[] = [];
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    const v = centre.clone().addScaledVector(tin, x * 0.07 * s).addScaledVector(upV, y * 0.07 * s).addScaledVector(u, z * 0.06 * s);
    pos.setXYZ(i, v.x, v.y, v.z);
    const n = 0.85 + 0.3 * hash(i, 7, 3);
    col.push(0.5 * n, 0.3 * n, 0.27 * n); // flesh pink; a saturated red read as a red dot in the corner
  }
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.deleteAttribute('uv');
  geo.computeVertexNormals();
  return { geo, att: Array.from({ length: pos.count }, () => ({ i0: j, i1: j, t: 0, b: 1 })) };
}

// ------------------------------------------------------------------------------------------------ build

export function buildEyes(input: EyesInput): EyesBuild {
  const s = input.scale;
  const env = paintEnv();
  const veinTex = new THREE.CanvasTexture(paintVeins(7));
  veinTex.wrapS = THREE.RepeatWrapping; veinTex.anisotropy = 4;
  const textures: THREE.Texture[] = [env, veinTex];
  const statics = new THREE.Group(); statics.name = 'eyes-static';
  const morphMeshes: THREE.Mesh[] = [];

  const rimMat = new THREE.MeshPhysicalMaterial({ map: input.headTexture, vertexColors: true, roughness: 0.7, specularIntensity: 0.15, side: THREE.DoubleSide });
  const lashMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, side: THREE.DoubleSide, alphaToCoverage: true, transparent: false });
  const carMat = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.6, specularIntensity: 0.3, clearcoat: 0.25, clearcoatRoughness: 0.4 });

  const makeSide = (rig0: EyeRig, loop: number[], photo: HTMLCanvasElement | null | undefined, seed: number) => {
    // The (subdivided, hence slightly shrunk) lid margin must stay outside the ball: shrink the ball if needed.
    // Surrounding skin (lids, under-eye, corners) must also stay outside it, or the ball pokes through the cheek:
    // push the ball back first (keeps its size), then shrink only if still needed.
    const c0 = new THREE.Vector3(...rig0.center), R0 = rig0.radius;
    const inLoop = new Set(loop), skin: THREE.Vector3[] = [];
    for (let i = 0; i < input.positions.length / 3; i++) {
      if (inLoop.has(i)) continue;
      const v = new THREE.Vector3().fromArray(input.positions, i * 3);
      if (v.distanceTo(c0) < R0 * 1.8) skin.push(v);
    }
    const clear = 0.06 * s, minSkin = () => Math.min(Infinity, ...skin.map(v => v.distanceTo(c0)));
    for (let back = 0; back < 0.4 * R0 && minSkin() < R0 + clear; back += 0.01 * s) c0.z -= 0.01 * s;
    const minD = Math.min(minSkin() - clear + 0.025 * s, ...loop.map(i => c0.distanceTo(new THREE.Vector3().fromArray(input.positions, i * 3))));
    const rig: EyeRig = { ...rig0, center: [c0.x, c0.y, c0.z], radius: Math.max(R0 * 0.8, Math.min(R0, minD - 0.025 * s)) };
    const lid = analyseLid(loop, rig, input.positions);
    const irisCanvas = paintIris(input.irisColor, photo ?? null, seed);
    const irisTex = new THREE.CanvasTexture(irisCanvas);
    irisTex.colorSpace = THREE.SRGBColorSpace; irisTex.anisotropy = 8;
    textures.push(irisTex);
    const { mesh: ball, u } = makeEyeball(rig, irisTex, veinTex, env, input.scleraColor);
    u.uInnerAtMin.value = lid.innerAtMin ? 1 : 0;
    const group = new THREE.Group();
    group.position.fromArray(rig.center);
    group.add(ball);
    group.userData.irisCanvas = irisCanvas;

    for (const [{ geo, att }, mat] of [[buildRim(lid, input.uvs, s), rimMat], [buildLashes(lid, s, seed * 13 + 1), lashMat], [buildCaruncle(lid, s), carMat]] as const) {
      attachedGeometry(geo, att, lid, input.morphs);
      const m = new THREE.Mesh(geo, mat);
      m.morphTargetInfluences = input.morphs.map(() => 0);
      m.frustumCulled = false;
      statics.add(m); morphMeshes.push(m);
    }

    // Per frame: current lid aperture (head space) + camera in eyeball space.
    const rimMesh = morphMeshes[morphMeshes.length - 3];

    // Aperture mask: an invisible cap over the lid opening marks the stencil; the ball draws only there.
    // Whatever the lid geometry or gaze, no part of the ball can show outside the eye opening.
    const cap = new THREE.BufferGeometry().setFromPoints(lid.P);
    const flat = lid.P.map(p => new THREE.Vector2(p.x, p.y));
    cap.setIndex(THREE.ShapeUtils.triangulateShape(flat, []).flat());
    attachedGeometry(cap, lid.P.map((_, j) => ({ i0: j, i1: j, t: 0, b: 1 })), lid, input.morphs);
    const capMesh = new THREE.Mesh(cap, new THREE.MeshBasicMaterial({
      colorWrite: false, depthWrite: false, side: THREE.DoubleSide,
      stencilWrite: true, stencilRef: 1, stencilFunc: THREE.AlwaysStencilFunc, stencilZPass: THREE.ReplaceStencilOp,
    }));
    capMesh.renderOrder = 1; capMesh.frustumCulled = false;
    capMesh.morphTargetInfluences = input.morphs.map(() => 0);
    statics.add(capMesh); morphMeshes.push(capMesh);
    const bm = ball.material as THREE.Material;
    Object.assign(bm, { stencilWrite: true, stencilRef: 1, stencilFunc: THREE.EqualStencilFunc, stencilZPass: THREE.KeepStencilOp, stencilWriteMask: 0 });
    ball.renderOrder = 2;
    const cur = lid.P.map(p => p.clone());
    const inv = new THREE.Matrix4(), tmp = new THREE.Vector3();
    const active = input.morphs.map(m => lid.loop.some(i => m[i * 3] !== 0 || m[i * 3 + 1] !== 0 || m[i * 3 + 2] !== 0));
    ball.onBeforeRender = (_r, _s, camera) => {
      const inf = rimMesh.morphTargetInfluences ?? [];
      lid.loop.forEach((vi, j) => {
        cur[j].copy(lid.P[j]);
        for (let k = 0; k < input.morphs.length; k++) {
          const w = inf[k]; if (!w || !active[k]) continue;
          const m = input.morphs[k];
          cur[j].x += m[vi * 3] * w; cur[j].y += m[vi * 3 + 1] * w; cur[j].z += m[vi * 3 + 2] * w;
        }
      });
      const ae = (j: number): V2 => { tmp.copy(cur[j]).sub(lid.C); return [Math.atan2(tmp.x, tmp.z), Math.atan2(tmp.y, Math.hypot(tmp.x, tmp.z))]; };
      const up = lid.upper.map(ae), lo = lid.lower.map(ae);
      const a0 = Math.min(up[0][0], up[up.length - 1][0]), a1 = Math.max(up[0][0], up[up.length - 1][0]);
      const at = (ch: V2[], a: number) => {
        for (let k = 0; k + 1 < ch.length; k++) {
          const [x0, y0] = ch[k], [x1, y1] = ch[k + 1];
          if ((a - x0) * (a - x1) <= 0 && x0 !== x1) return y0 + ((a - x0) / (x1 - x0)) * (y1 - y0);
        }
        return ch.reduce((b, p) => (Math.abs(p[0] - a) < Math.abs(b[0] - a) ? p : b))[1];
      };
      u.uLidAz.value.set(a0, a1);
      u.uLid.value.forEach((v, k) => { const a = a0 + ((a1 - a0) * k) / (NB - 1); v.set(at(up, a), at(lo, a)); });
      if (group.parent) inv.copy(group.parent.matrixWorld).invert(); else inv.identity();
      u.uHeadFromWorld.value.copy(inv);
      camera.getWorldPosition(u.uCamObj.value); ball.worldToLocal(u.uCamObj.value);
    };
    return group;
  };

  const eyeL = makeSide(input.rigL, input.loopL, input.irisL, 3);
  const eyeR = makeSide(input.rigR, input.loopR, input.irisR, 5);
  eyeL.name = 'eyeL'; eyeR.name = 'eyeR';

  return {
    eyeL, eyeR, static: statics, morphMeshes,
    dispose() {
      for (const root of [eyeL, eyeR, statics]) root.traverse(o => {
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        m.geometry.dispose();
        (Array.isArray(m.material) ? m.material : [m.material]).forEach(x => x.dispose());
      });
      textures.forEach(t => t.dispose());
    },
  };
}
