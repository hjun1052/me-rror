// Mouth interior: individual procedural teeth on parabolic dental arches, wet gums, an articulated
// tongue, a skinned oral cavity (palate fixed to the skull, floor riding the jaw) and an inward-curling
// inner-lip strip that gives the mouth opening real lip thickness. Everything inside is darkened by a
// depth-behind-the-lips occlusion term (the interior is shadowed by the head).
// Units cm, head frame (+x person's left, +y up, +z forward).
import * as THREE from 'three';
import type { HeadMesh, V3 } from '../recon/head';
import { SHAPES } from '../rig/rig';
import type { Viseme } from '../types';

export interface MouthInput {
  mouth: HeadMesh['mouth']; jawPivot: V3; scale: number;
  positions: Float32Array; uvs: Float32Array; morphs: Float32Array[];
  lipLoop: number[];
  headTexture: THREE.Texture;
  lipColor?: [number, number, number];
}
export interface MouthBuild {
  head: THREE.Object3D;
  jaw: THREE.Object3D;
  morphMeshes: THREE.Mesh[];
  update(visemes: Partial<Record<Viseme, number>>, jawOpen: number, dt: number): void;
  dispose(): void;
}

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const sstep = (a: number, b: number, x: number) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const srgb = (c: readonly number[]) => new THREE.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace);
/** Superellipse coordinate: sign(c)|c|^(2/p). */
const se = (c: number, p: number) => Math.sign(c) * Math.pow(Math.abs(c), 2 / p);

// ---------------------------------------------------------------------------------------------
// Occlusion: multiply the final colour by a falloff of depth behind the (curved) lip line, so the
// interior gets darker the deeper it is, specular included. Opening the jaw lets more light in.
interface Occ { ref: { value: THREE.Vector4 }; lambda: { value: number }; min: { value: number }; fwd: { value: THREE.Vector3 } }
// Only light entering through the mouth opening reaches the interior: directional lights are masked by
// how much they come from the face's front (uMouthFwd = head +z in view space, set per draw).
const LIGHTS_MASKED = THREE.ShaderChunk.lights_fragment_begin.replace(
  'getDirectionalLightInfo( directionalLight, directLight );',
  'getDirectionalLightInfo( directionalLight, directLight ); directLight.color *= smoothstep( 0.15, 0.75, dot( directLight.direction, uMouthFwd ) );');
/** fill: light bounced in through the opening (a fraction of albedo), so faces away from the lights aren't black. */
function occlude<M extends THREE.Material>(mat: M, U: Occ, d0: number, fill = 0.1): M {
  mat.onBeforeCompile = sh => {
    Object.assign(sh.uniforms, { uOccRef: U.ref, uOccLambda: U.lambda, uOccMin: U.min, uMouthFwd: U.fwd });
    sh.vertexShader = 'uniform vec4 uOccRef;\nvarying float vOccDepth;\n' + sh.vertexShader.replace('#include <project_vertex>',
      `#include <project_vertex>
      { float dx = min(abs(transformed.x - uOccRef.x), uOccRef.w); vOccDepth = uOccRef.y - uOccRef.z * dx * dx - transformed.z; }`);
    sh.fragmentShader = 'uniform float uOccLambda;\nuniform float uOccMin;\nuniform vec3 uMouthFwd;\nvarying float vOccDepth;\n' + sh.fragmentShader
      .replace('#include <lights_fragment_begin>', LIGHTS_MASKED)
      .replace('#include <opaque_fragment>', `#include <opaque_fragment>
      { float k = max(vOccDepth - ${d0.toFixed(4)}, 0.0) / uOccLambda;
        gl_FragColor.rgb = (gl_FragColor.rgb + diffuseColor.rgb * ${fill.toFixed(3)}) * mix(uOccMin, 1.0, exp(-k * k)); }`);
  };
  mat.customProgramCacheKey = () => `mouthOcc${d0.toFixed(4)}_${fill}`;
  return mat;
}
/** Keep U.fwd = the object's +z in view space (all mouth parts share the head orientation). */
function trackForward(o: THREE.Object3D, U: Occ) {
  o.onBeforeRender = (_r, _s, cam) => { U.fwd.value.set(0, 0, 1).transformDirection(o.matrixWorld).transformDirection(cam.matrixWorldInverse); };
}

// ---------------------------------------------------------------------------------------------
// Dental arches. Control points (x, depth behind the central incisors), cm, for the upper arch
// through the tooth centres; the lower arch sits inside it (overjet) and slightly narrower.
const UPPER_ARCH: [number, number][] = [[0, 0], [0.42, 0.04], [0.82, 0.2], [1.2, 0.48], [1.5, 0.85], [1.72, 1.3], [1.9, 1.85], [2.06, 2.45], [2.2, 3.1], [2.32, 3.8], [2.42, 4.5], [2.5, 5.3]];
const LOWER_ARCH: [number, number][] = UPPER_ARCH.map(([x, d]) => [x * 0.91, d * 0.96 + 0.27]);

type Kind = 'I' | 'C' | 'P' | 'M';
/** w mesio-distal width, h crown height, b labio-lingual half thickness at the neck, lift = occlusal
 *  offset toward +y relative to the arch's reference edge, tilt = crown proclination (rad). */
interface ToothSpec { k: Kind; w: number; h: number; b: number; lift: number; tilt: number }
const UPPER_TEETH: ToothSpec[] = [
  { k: 'I', w: 0.86, h: 1.05, b: 0.34, lift: 0, tilt: 0.3 },
  { k: 'I', w: 0.66, h: 0.9, b: 0.3, lift: 0.06, tilt: 0.28 },
  { k: 'C', w: 0.76, h: 1.0, b: 0.4, lift: 0.02, tilt: 0.16 },
  { k: 'P', w: 0.7, h: 0.82, b: 0.45, lift: 0.1, tilt: 0.08 },
  { k: 'P', w: 0.66, h: 0.78, b: 0.45, lift: 0.12, tilt: 0.05 },
  { k: 'M', w: 1.02, h: 0.72, b: 0.54, lift: 0.14, tilt: 0 },
  { k: 'M', w: 0.92, h: 0.68, b: 0.52, lift: 0.16, tilt: -0.05 },
];
const LOWER_TEETH: ToothSpec[] = [
  { k: 'I', w: 0.53, h: 0.9, b: 0.29, lift: 0, tilt: 0.2 },
  { k: 'I', w: 0.59, h: 0.95, b: 0.3, lift: 0, tilt: 0.18 },
  { k: 'C', w: 0.69, h: 1.05, b: 0.38, lift: 0.03, tilt: 0.1 },
  { k: 'P', w: 0.7, h: 0.85, b: 0.38, lift: -0.07, tilt: 0.04 },
  { k: 'P', w: 0.71, h: 0.8, b: 0.42, lift: -0.08, tilt: 0 },
  { k: 'M', w: 1.1, h: 0.75, b: 0.52, lift: -0.08, tilt: -0.05 },
  { k: 'M', w: 1.05, h: 0.7, b: 0.5, lift: -0.07, tilt: -0.08 },
];

function makeArch(ctrl: [number, number][], cx: number, y: number, zA: number, S: number, ws: number) {
  const pts: THREE.Vector3[] = [];
  for (let i = ctrl.length - 1; i > 0; i--) pts.push(new THREE.Vector3(cx - ctrl[i][0] * S * ws, y, zA - ctrl[i][1] * S));
  for (const c of ctrl) pts.push(new THREE.Vector3(cx + c[0] * S * ws, y, zA - c[1] * S));
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  curve.arcLengthDivisions = 400;
  const L = curve.getLength();
  return (s: number) => {
    const u = THREE.MathUtils.clamp(0.5 + s / L, 0, 1);
    const p = curve.getPointAt(u), T = curve.getTangentAt(u).setY(0).normalize();
    return { p, T, N: new THREE.Vector3(-T.z, 0, T.x) };
  };
}
type ArchFn = ReturnType<typeof makeArch>;

interface Placed { sp: ToothSpec; w: number; s: number; s0: number; s1: number; y: number }
function placeTeeth(specs: ToothSpec[], y0: number, S: number, wScale: number): Placed[] {
  const out: Placed[] = [];
  for (const side of [-1, 1]) {
    let acc = 0.008 * S;
    for (const sp of specs) {
      const w = sp.w * wScale, gap = 0.012 * S;
      out.push({ sp, w, s: side * (acc + w / 2), s0: side < 0 ? -(acc + w) : acc, s1: side < 0 ? -acc : acc + w, y: y0 + sp.lift * S });
      acc += w + gap;
    }
  }
  return out.sort((a, b) => a.s - b.s);
}

/** Tooth frame: X mesio-distal, R toward the root (crown tilted labially), Z labial. */
function toothFrame(arch: ArchFn, s: number, tilt: number, upper: boolean) {
  const { p, T, N } = arch(s);
  const R = new THREE.Vector3(0, upper ? 1 : -1, 0).addScaledVector(N, -Math.tan(tilt)).normalize();
  const Z = N.clone().addScaledVector(R, -N.dot(R)).normalize();
  const X = new THREE.Vector3().crossVectors(R, Z).normalize();
  if (X.dot(T) < 0) X.negate();
  return { p, X, R, Z };
}

interface Buf { pos: number[]; col: number[]; idx: number[] }
const newBuf = (): Buf => ({ pos: [], col: [], idx: [] });
function toGeometry(b: Buf) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(b.pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(b.col, 3));
  g.setIndex(b.idx);
  g.computeVertexNormals();
  return g;
}

const ENAMEL = [232, 224, 204], EDGE = [176, 184, 194], NECK = [222, 200, 162], CANINE = [224, 210, 182], BACK = [222, 200, 178];
/** One crown + root as a closed lofted superellipse tube, in the tooth frame. */
function addTooth(buf: Buf, pl: Placed, arch: ArchFn, upper: boolean, S: number, rnd: () => number) {
  const { sp } = pl, { k } = sp;
  const w = pl.w, h = sp.h * S, b0 = sp.b * S, root = 0.5 * S, L = h + root;
  const f = toothFrame(arch, pl.s, sp.tilt + (rnd() - 0.5) * 0.08, upper);
  // Natural irregularity: small rotation about the long axis and a slight labial/vertical offset.
  const spin = (rnd() - 0.5) * 0.12;
  f.X.applyAxisAngle(f.R, spin); f.Z.applyAxisAngle(f.R, spin);
  const o = new THREE.Vector3(f.p.x, pl.y + (rnd() - 0.5) * 0.04 * S, f.p.z).addScaledVector(f.Z, (rnd() - 0.5) * 0.04 * S);
  const ROWS = 18, COLS = 28, base = buf.pos.length / 3;
  const tint = srgb(k === 'C' ? CANINE : k === 'I' ? ENAMEL : BACK).multiplyScalar(0.9 + 0.1 * rnd());
  tint.g *= 0.985 + 0.015 * rnd(); tint.b *= 0.96 + 0.04 * rnd();
  const cEdge = srgb(EDGE), cNeck = srgb(NECK), c = new THREE.Color();
  const put = (x: number, y: number, z: number) => {
    const v = o.clone().addScaledVector(f.X, x).addScaledVector(f.R, y).addScaledVector(f.Z, z);
    buf.pos.push(v.x, v.y, v.z);
    const tc = y / h;
    c.copy(tint);
    if (k === 'I' || k === 'C') c.lerp(cEdge, (k === 'I' ? 0.85 : 0.4) * (1 - sstep(0, 0.36, tc)));
    c.lerp(cNeck, 0.7 * sstep(0.62, 1.0, tc));
    buf.col.push(c.r, c.g, c.b);
  };
  const capH = (k === 'P' ? 0.24 : 0.26) * S;
  for (let i = 0; i <= ROWS; i++) {
    const y = L * Math.pow(i / ROWS, 1.45), tc = y / h;
    let a: number, b: number, p: number;
    if (k === 'I') {
      a = (w / 2) * (0.8 + 0.2 * Math.sqrt(clamp01(y / (0.16 * S)))) * (1 - 0.3 * sstep(0.5, 1.05, tc));
      b = lerp(0.05 * S, b0, Math.pow(clamp01(tc / 0.9), 0.55)); p = 2.3;
    } else if (k === 'C') {
      a = (w / 2) * (0.18 + 0.82 * Math.sqrt(clamp01(y / (0.38 * S)))) * (1 - 0.3 * sstep(0.55, 1.05, tc));
      b = b0 * (0.3 + 0.7 * Math.sqrt(clamp01(y / (0.5 * S)))); p = 2.5;
    } else {
      const cap = Math.sqrt(1 - (1 - clamp01(y / capH)) ** 2);
      a = (w / 2) * (0.2 + 0.8 * cap) * (1 - 0.2 * sstep(0.6, 1.05, tc));
      b = b0 * (0.2 + 0.8 * cap); p = 2.6;
    }
    if (y > h) { const r = (y - h) / root; a *= lerp(1, 0.5, r); b *= lerp(1, 0.75, r); }
    for (let j = 0; j < COLS; j++) {
      const th = (j / COLS) * Math.PI * 2, ct = Math.cos(th), st = Math.sin(th);
      let z = b * se(st, p);
      if (k === 'I' && z < 0) z *= 0.8; // flatter, shovel-like lingual side
      let yy = y;
      if (k === 'P' || k === 'M') {
        const cusp = k === 'P' ? st * st : Math.pow(Math.abs(Math.sin(2 * th)), 1.5);
        yy -= 0.07 * S * cusp * (1 - clamp01(y / capH)) * (y > 0 ? 1 : 0);
      }
      put(a * se(ct, p), yy, z);
    }
  }
  const tip = buf.pos.length / 3; put(0, k === 'C' ? -0.03 * S : k === 'I' ? 0 : 0.03 * S, 0);
  const end = buf.pos.length / 3; put(0, L + 0.1 * S, 0);
  const tris: number[] = [];
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) {
    const a = base + i * COLS + j, b = base + i * COLS + (j + 1) % COLS, c2 = a + COLS, d = b + COLS;
    tris.push(a, b, d, a, d, c2);
  }
  for (let j = 0; j < COLS; j++) {
    tris.push(tip, base + (j + 1) % COLS, base + j);
    tris.push(end, base + ROWS * COLS + j, base + ROWS * COLS + (j + 1) % COLS);
  }
  // Outward winding: positive signed volume about the tooth centre.
  const P = buf.pos, cen = o.clone().addScaledVector(f.R, L / 2);
  let vol = 0;
  for (let t = 0; t < tris.length; t += 3) {
    const [A, B, C] = [tris[t], tris[t + 1], tris[t + 2]].map(i => new THREE.Vector3(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]).sub(cen));
    vol += A.dot(B.cross(C));
  }
  if (vol < 0) for (let t = 0; t < tris.length; t += 3) [tris[t + 1], tris[t + 2]] = [tris[t + 2], tris[t + 1]];
  buf.idx.push(...tris);
}

/** Gum: a profile swept along the arch, wrapping the tooth necks; scalloped margin with papillae. */
function buildGum(arch: ArchFn, placed: Placed[], upper: boolean, S: number) {
  const buf = newBuf();
  const interp = (s: number, g: (p: Placed) => number) => {
    if (s <= placed[0].s) return g(placed[0]);
    for (let i = 0; i < placed.length - 1; i++) if (s <= placed[i + 1].s) {
      const t = (s - placed[i].s) / (placed[i + 1].s - placed[i].s);
      return lerp(g(placed[i]), g(placed[i + 1]), t);
    }
    return g(placed[placed.length - 1]);
  };
  const scallop = (s: number) => {
    for (const p of placed) if (s >= p.s0 && s <= p.s1) return Math.pow(Math.sin(Math.PI * (s - p.s0) / (p.s1 - p.s0)), 0.7);
    return Math.abs(s) > Math.max(...placed.map(p => Math.abs(p.s))) ? 1 : 0;
  };
  // (labial offset beyond neck thickness, height above margin, how much the height follows the zenith)
  const PROF: [number, number, number][] = [
    [0.15, 0.95, 1], [0.17, 0.62, 1], [0.15, 0.36, 0.8], [0.1, 0.16, 0.4], [0.045, 0.04, 0], [-0.015, -0.02, 0],
    [-1, 0.06, 0], // crest: n = 0 (between labial and lingual)
    [-0.015, -0.02, 0], [0.045, 0.04, 0], [0.11, 0.18, 0.4], [0.28, 0.5, 0.8], [0.52, 0.85, 1],
  ];
  const COLS = PROF.length;
  const sEnd = Math.max(...placed.map(p => Math.max(Math.abs(p.s1), Math.abs(p.s0)))) + 0.15 * S;
  const N_S = 260;
  const cMargin = srgb([232, 146, 146]), cAtt = srgb([214, 118, 124]), cDeep = srgb([168, 72, 84]), c = new THREE.Color();
  for (let i = 0; i <= N_S; i++) {
    const s = -sEnd + (2 * sEnd * i) / N_S;
    const h = interp(s, p => p.sp.h * S), bN = interp(s, p => p.sp.b * S), tilt = interp(s, p => p.sp.tilt), y = interp(s, p => p.y);
    const pap = interp(s, p => (p.sp.k === 'I' || p.sp.k === 'C' ? 0.3 : p.sp.k === 'P' ? 0.2 : 0.14) * p.sp.h * S);
    const mh = h - pap * (1 - scallop(s));
    const f = toothFrame(arch, s, tilt, upper);
    const o = new THREE.Vector3(f.p.x, y, f.p.z).addScaledVector(f.R, mh);
    PROF.forEach(([dn, v, wa], j) => {
      const side = j < 6 ? 1 : j > 6 ? -1 : 0;
      const n = side === 0 ? 0 : side * (bN + dn * S);
      const vv = v * S + wa * (h - mh);
      const q = o.clone().addScaledVector(f.Z, n).addScaledVector(f.R, vv);
      buf.pos.push(q.x, q.y, q.z);
      const m = j === 6 ? 0 : Math.min(Math.abs(j - 6), 6);
      c.copy(m <= 2 ? cMargin : m === 3 ? cAtt : cAtt).lerp(cDeep, m >= 5 ? 0.85 : m === 4 ? 0.35 : 0);
      if (m <= 2) c.lerp(cAtt, 0.15 * (2 - m));
      buf.col.push(c.r, c.g, c.b);
    });
  }
  for (let i = 0; i < N_S; i++) for (let j = 0; j < COLS - 1; j++) {
    const a = i * COLS + j, b = a + 1, c2 = a + COLS, d = c2 + 1;
    buf.idx.push(a, c2, b, b, c2, d);
  }
  const geo = toGeometry(buf);
  // Orient so the labial side faces outward (+N at the front).
  const nrm = geo.getAttribute('normal'), mid = (N_S / 2) * COLS + 2;
  if (nrm.getZ(mid) < 0) {
    const ix = geo.getIndex()!.array as Uint32Array | Uint16Array;
    for (let t = 0; t < ix.length; t += 3) { const tmp = ix[t + 1]; ix[t + 1] = ix[t + 2]; ix[t + 2] = tmp; }
    geo.computeVertexNormals();
  }
  return geo;
}

// ---------------------------------------------------------------------------------------------
// Tongue: a lofted body along a bendable centreline (tip at d = 0, root at d = L).
interface TongueParams { tip: number; back: number; low: number; fwd: number; out: number; groove: number }
function tongueTexture() {
  const N = 256, cv = document.createElement('canvas'); cv.width = cv.height = N;
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = 'rgb(214,118,122)'; ctx.fillRect(0, 0, N, N);
  let seed = 7; const r = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 9000; i++) { // fungiform / filiform papillae
    const x = r() * N, y = r() * N, l = r();
    ctx.fillStyle = l < 0.5 ? `rgba(236,160,160,${0.1 + 0.15 * r()})` : `rgba(160,70,78,${0.08 + 0.12 * r()})`;
    ctx.beginPath(); ctx.arc(x, y, 0.6 + 1.2 * r(), 0, Math.PI * 2); ctx.fill();
  }
  // Median sulcus along the top (u = 0.5 with the seam underneath), whitish coat further back.
  const g = ctx.createLinearGradient(0, 0, N, 0);
  g.addColorStop(0.44, 'rgba(120,40,50,0)'); g.addColorStop(0.5, 'rgba(120,40,50,0.35)'); g.addColorStop(0.56, 'rgba(120,40,50,0)');
  ctx.fillStyle = g; ctx.fillRect(0, N * 0.08, N, N);
  const c = ctx.createLinearGradient(0, 0, 0, N);
  c.addColorStop(0.3, 'rgba(235,210,205,0)'); c.addColorStop(1, 'rgba(235,210,205,0.35)');
  ctx.fillStyle = c; ctx.fillRect(N * 0.3, 0, N * 0.4, N);
  const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; t.anisotropy = 4;
  return t;
}

function buildTongue(S: number, tipPos: THREE.Vector3, cx: number) {
  const ROWS = 44, COLS = 32, L = 6.0 * S;
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array((ROWS + 1) * (COLS + 1) * 3), uv = new Float32Array((ROWS + 1) * (COLS + 1) * 2);
  const idx: number[] = [];
  for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) {
    const a = i * (COLS + 1) + j, b = a + 1, c = a + COLS + 1, d = c + 1;
    idx.push(a, d, b, a, c, d);
  }
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx);
  const ds = Array.from({ length: ROWS + 1 }, (_, i) => L * Math.pow(i / ROWS, 1.3));
  // Centreline from the tip backward; alpha > 0 descends going back. Bends are anchored mid-body
  // (d ~ 2.4) so a tip curl raises the tip instead of dropping the body.
  const centerline = (P: TongueParams) => {
    const cz = new Float32Array(ROWS + 1), cy = new Float32Array(ROWS + 1), al = new Float32Array(ROWS + 1);
    for (let i = 0; i <= ROWS; i++) {
      const d = ds[i];
      al[i] = -0.16 * (1 - sstep(0, 1.6 * S, d)) + 1.3 * sstep(2.7 * S, 5.6 * S, d)
        + P.tip * 1.9 * (1 - sstep(0, 1.9 * S, d)) - P.out * 0.25 * (1 - sstep(0, 1.2 * S, d)) - P.back * 0.15 * sstep(2.6 * S, 4.4 * S, d);
      if (i > 0) { const a = (al[i] + al[i - 1]) / 2, dd = d - ds[i - 1]; cz[i] = cz[i - 1] - Math.cos(a) * dd; cy[i] = cy[i - 1] - Math.sin(a) * dd; }
    }
    return { cz, cy, al };
  };
  const iA = ds.findIndex(d => d >= 2.4 * S);
  const rest = centerline({ tip: 0, back: 0, low: 0, fwd: 0, out: 0, groove: 0 });
  const shape = (P: TongueParams) => {
    const C = centerline(P), oz = rest.cz[iA] - C.cz[iA], oy = rest.cy[iA] - C.cy[iA];
    const tipR = 0.92 * S, Wmax = 1.6 * S;
    for (let i = 0; i <= ROWS; i++) {
      const d = ds[i], alpha = C.al[i], cz = C.cz[i] + oz, cy = C.cy[i] + oy;
      const bump = (c: number, wd: number) => Math.exp(-(((d - c * S) / (wd * S)) ** 2));
      const dy = P.back * 0.85 * S * bump(3.2, 1.0) + P.fwd * 0.3 * S * bump(1.6, 1.1) + P.tip * 0.6 * S * (1 - sstep(0.8 * S, 3.4 * S, d)) + P.out * 0.25 * S * (1 - sstep(0.5 * S, 2.5 * S, d))
        - P.low * (0.12 * S + 0.3 * S * sstep(0.3 * S, 2.6 * S, d));
      const dz = P.fwd * 0.35 * S + P.tip * S * (0.1 + 0.5 * (1 - sstep(0, 2.6 * S, d))) - P.back * 0.2 * S - P.low * 0.08 * S + P.out * 0.75 * S * (1 - sstep(0.4 * S, 3.0 * S, d));
      const rr = clamp01(d / tipR), round = Math.sqrt(1 - (1 - rr) ** 2);
      const W = round * (tipR + (Wmax - tipR) * sstep(tipR * 0.6, 2.9 * S, d)) * (1 - 0.3 * sstep(4.4 * S, L, d)) * (1 + 0.07 * P.low - 0.06 * P.groove);
      const Ht = round * (0.22 + 0.68 * sstep(0.2 * S, 2.8 * S, d)) * S * (1 - 0.25 * P.low + 0.1 * P.back);
      const Hb = round * (0.16 + 0.72 * sstep(0.3 * S, 3.0 * S, d)) * S;
      const ca = Math.cos(alpha), sa = Math.sin(alpha);
      for (let j = 0; j <= COLS; j++) {
        const ph = -Math.PI / 2 + (j / COLS) * Math.PI * 2, c = Math.cos(ph), s = Math.sin(ph);
        const x = W * se(c, 2.4);
        let y = (s > 0 ? Ht : Hb) * se(s, s > 0 ? 3.0 : 2.4);
        if (s > 0) y -= (0.05 + 0.13 * P.groove) * S * Math.exp(-((x / (0.3 * W + 1e-4)) ** 2)) * sstep(0.3 * S, 1.6 * S, d) * round;
        const k = (i * (COLS + 1) + j) * 3;
        // up = (0, cos a, -sin a) in (y, z)
        pos[k] = cx + x;
        pos[k + 1] = tipPos.y + cy + dy + y * ca;
        pos[k + 2] = tipPos.z + cz + dz - y * sa;
        uv[(i * (COLS + 1) + j) * 2] = j / COLS; uv[(i * (COLS + 1) + j) * 2 + 1] = d / L;
      }
    }
    geo.getAttribute('position').needsUpdate = true;
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
  };
  return { geo, shape };
}

// ---------------------------------------------------------------------------------------------
/** Ordered boundary loop of the mouth opening in an indexed mesh (helper for integration). */
export function findLipLoop(index: ArrayLike<number>, positions: ArrayLike<number>, mouthCenter: V3): number[] {
  const count = new Map<string, number>();
  const key = (a: number, b: number) => (a < b ? `${a},${b}` : `${b},${a}`);
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const kk = key(index[t + k], index[t + (k + 1) % 3]); count.set(kk, (count.get(kk) ?? 0) + 1);
  }
  const next = new Map<number, number>();
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3];
    if (count.get(key(a, b)) === 1) next.set(a, b);
  }
  let best: number[] = [], bestD = Infinity;
  const seen = new Set<number>();
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop: number[] = [];
    for (let v: number | undefined = start; v !== undefined && !seen.has(v); v = next.get(v)) { seen.add(v); loop.push(v); }
    let x = 0, y = 0, z = 0;
    for (const v of loop) { x += positions[v * 3]; y += positions[v * 3 + 1]; z += positions[v * 3 + 2]; }
    const n = loop.length || 1;
    const d = Math.hypot(x / n - mouthCenter[0], y / n - mouthCenter[1], z / n - mouthCenter[2]);
    if (d < bestD) { bestD = d; best = loop; }
  }
  return best;
}

function textureSampler(tex: THREE.Texture) {
  try {
    const img = tex.image as CanvasImageSource | undefined;
    if (!img) return null;
    const W = 1024, H = 1024, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
    const ctx = cv.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(img, 0, 0, W, H);
    const d = ctx.getImageData(0, 0, W, H).data;
    return (u: number, v: number): [number, number, number] => {
      const px = Math.round(u * (W - 1)), py = Math.round((tex.flipY ? 1 - v : v) * (H - 1));
      let r = 0, g = 0, b = 0, n = 0;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const x = Math.min(W - 1, Math.max(0, px + dx)), y = Math.min(H - 1, Math.max(0, py + dy)), i = (y * W + x) * 4;
        r += d[i]; g += d[i + 1]; b += d[i + 2]; n++;
      }
      return [r / n, g / n, b / n];
    };
  } catch { return null; }
}

// ---------------------------------------------------------------------------------------------
export function buildMouth(input: MouthInput): MouthBuild {
  const { mouth: m, positions: P, lipLoop } = input;
  const S = input.scale;
  const cx = m.center[0];
  const head = new THREE.Group(); head.name = 'mouthHead';
  const jaw = new THREE.Group(); jaw.name = 'mouthJaw';

  // Lip line geometry (rest): corners, curvature, half width.
  const LP = lipLoop.map(i => new THREE.Vector3(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]));
  let iMin = 0, iMax = 0;
  LP.forEach((p, i) => { if (p.x < LP[iMin].x) iMin = i; if (p.x > LP[iMax].x) iMax = i; });
  const hw = Math.max(1e-3, (LP[iMax].x - LP[iMin].x) / 2);
  const zFront = Math.max(m.upperInner[2], m.lowerInner[2]);
  const zCorner = (LP[iMin].z + LP[iMax].z) / 2;
  const curv = Math.max(0, (zFront - zCorner) / (hw * hw));
  const refZ = (x: number) => { const dx = Math.min(Math.abs(x - cx), hw); return zFront - curv * dx * dx; };

  // Occlusion reference uses a flatter lip curve: the lateral interior is shadowed by the cheeks.
  const occ: Occ = { ref: { value: new THREE.Vector4(cx, zFront, 0.7 * curv, hw) }, lambda: { value: 0.78 * S }, min: { value: 0.05 }, fwd: { value: new THREE.Vector3(0, 0, 1) } };

  // ---- Teeth & gums
  const ws = THREE.MathUtils.clamp(m.width / (4.3 * S), 0.9, 1.12);
  const wScale = S * (1 + (ws - 1) * 0.6);
  const zA = m.upperInner[2] - 0.66 * S;           // upper central incisor centre line
  const yU = m.upperInner[1] - 0.28 * S;            // upper incisal edge: shows just below the upper lip
  // Lower incisal edge: overbite when the scan's lips are sealed, else just under the lower lip line (teeth apart at rest).
  const yL = Math.min(yU + 0.24 * S, m.lowerInner[1] - 0.12 * S);
  const upperArch = makeArch(UPPER_ARCH, cx, yU, zA, S, ws);
  const lowerArch = makeArch(LOWER_ARCH, cx, yL, zA, S, ws);
  const upperPl = placeTeeth(UPPER_TEETH, yU, S, wScale), lowerPl = placeTeeth(LOWER_TEETH, yL, S, wScale);
  let seed = 12345; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const teethMat = occlude(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.34, clearcoat: 0.35, clearcoatRoughness: 0.2, sheen: 0.2, sheenColor: new THREE.Color(0.8, 0.85, 0.95) }), occ, 0.4 * S);
  const gumMat = occlude(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.42, clearcoat: 0.75, clearcoatRoughness: 0.22 }), occ, 0.4 * S);
  const mkTeeth = (pl: Placed[], arch: ArchFn, upper: boolean) => {
    const buf = newBuf();
    for (const p of pl) addTooth(buf, p, arch, upper, S, rnd);
    return new THREE.Mesh(toGeometry(buf), teethMat);
  };
  const upperTeeth = mkTeeth(upperPl, upperArch, true); upperTeeth.name = 'upperTeeth';
  const lowerTeeth = mkTeeth(lowerPl, lowerArch, false); lowerTeeth.name = 'lowerTeeth';
  const upperGum = new THREE.Mesh(buildGum(upperArch, upperPl, true, S), gumMat); upperGum.name = 'upperGum';
  const lowerGum = new THREE.Mesh(buildGum(lowerArch, lowerPl, false, S), gumMat); lowerGum.name = 'lowerGum';
  head.add(upperTeeth, upperGum);
  jaw.add(lowerTeeth, lowerGum);

  // Labial surface z of each arch as a function of x (mid-crown), for the lip strip depth.
  const labialZ = (arch: ArchFn, pl: Placed[]) => {
    const smax = Math.max(...pl.map(p => p.s1));
    const samples: [number, number][] = [];
    for (let i = 0; i <= 60; i++) {
      const s = -smax + (2 * smax * i) / 60, { p, N } = arch(s);
      const b = 0.3 * S;
      samples.push([p.x + N.x * b, p.z + N.z * b]);
    }
    return (x: number) => {
      let best = -Infinity;
      for (let i = 0; i < samples.length - 1; i++) {
        const [x0, z0] = samples[i], [x1, z1] = samples[i + 1];
        if ((x - x0) * (x - x1) <= 0 && x1 !== x0) best = Math.max(best, lerp(z0, z1, (x - x0) / (x1 - x0)));
      }
      return best === -Infinity ? samples[0][1] : best;
    };
  };
  const upperLabZ = labialZ(upperArch, upperPl), lowerLabZ = labialZ(lowerArch, lowerPl);

  // ---- Tongue (rides the jaw)
  const tongueTex = tongueTexture();
  const tongueMat = occlude(new THREE.MeshPhysicalMaterial({ map: tongueTex, bumpMap: tongueTex, bumpScale: 0.6, roughness: 0.45, clearcoat: 0.5, clearcoatRoughness: 0.3 }), occ, 0.8 * S);
  const tipPos = new THREE.Vector3(cx, yL - 0.58 * S, zA - 0.27 * S - 0.5 * S);
  const tongue = buildTongue(S, tipPos, cx);
  const tongueMesh = new THREE.Mesh(tongue.geo, tongueMat); tongueMesh.name = 'tongue';
  jaw.add(tongueMesh);
  const cur: TongueParams = { tip: 0, back: 0, low: 0, fwd: 0, out: 0, groove: 0 };
  const shown: TongueParams = { tip: -1, back: 0, low: 0, fwd: 0, out: 0, groove: 0 };
  tongue.shape(cur);

  // ---- Oral cavity: one closed-ish bag, skinned to a skull bone and a jaw bone so the floor follows
  // the mandible while the palate/pharynx stay put; no seams can open at any jaw angle.
  const yMid = m.center[1];
  const rimTop = m.upperInner[1] + 1.3 * S, rimBot = m.lowerInner[1] - 1.15 * S;
  const NPH = 48, NU = 28, Lb = 7.2 * S;
  const bagPos: number[] = [], bagCol: number[] = [], skI: number[] = [], skW: number[] = [], bagIdx: number[] = [];
  const cPal = srgb([200, 112, 118]), cMuc = srgb([122, 46, 52]), cFloor = srgb([104, 38, 44]), cc = new THREE.Color();
  for (let i = 0; i <= NU; i++) {
    const u = i / NU;
    const body = sstep(0, 0.32, u);
    const capT = clamp01((u - 0.7) / 0.3), cap = Math.cos(capT * Math.PI / 2);
    const depth = u < 0.7 ? u * Lb : 0.7 * Lb + 0.3 * Lb * Math.sin(capT * Math.PI / 2);
    const W = lerp(hw + 0.38 * S, 3.25 * S, body) * cap;
    const top = lerp(rimTop - yMid, 2.0 * S, sstep(0, 0.4, u)) * cap;
    const bot = lerp(yMid - rimBot, 2.9 * S, sstep(0, 0.45, u)) * cap;
    for (let j = 0; j < NPH; j++) {
      const ph = (j / NPH) * Math.PI * 2, c = Math.cos(ph), s = Math.sin(ph);
      const x = cx + W * se(c, 2.6);
      const y = yMid + (s > 0 ? top : bot) * se(s, 2.6);
      const zr = refZ(x) - 0.35 * S;
      const z = lerp(zr, zFront - 0.3 * S, body) - depth;
      bagPos.push(x, y, z);
      cc.copy(s > 0 ? cMuc.clone().lerp(cPal, s * (1 - sstep(0.15, 0.6, u))) : cMuc.clone().lerp(cFloor, -s));
      bagCol.push(cc.r, cc.g, cc.b);
      const wj = sstep(yMid + 0.5 * S, yMid - 0.7 * S, y) * (1 - 0.6 * sstep(0.7, 1, u));
      skI.push(0, 1, 0, 0); skW.push(1 - wj, wj, 0, 0);
    }
  }
  for (let i = 0; i < NU; i++) for (let j = 0; j < NPH; j++) {
    const a = i * NPH + j, b = i * NPH + (j + 1) % NPH, c = a + NPH, d = b + NPH;
    bagIdx.push(a, c, b, b, c, d);
  }
  const bagGeo = new THREE.BufferGeometry();
  bagGeo.setAttribute('position', new THREE.Float32BufferAttribute(bagPos, 3));
  bagGeo.setAttribute('color', new THREE.Float32BufferAttribute(bagCol, 3));
  bagGeo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skI, 4));
  bagGeo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skW, 4));
  bagGeo.setIndex(bagIdx); bagGeo.computeVertexNormals();
  const bagMat = occlude(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.55, side: THREE.DoubleSide }), occ, 0.8 * S);
  const bag = new THREE.SkinnedMesh(bagGeo, bagMat); bag.name = 'oralCavity';
  bag.frustumCulled = false;
  const boneHead = new THREE.Bone(), boneJaw = new THREE.Bone();
  head.add(boneHead); jaw.add(boneJaw);
  bag.bind(new THREE.Skeleton([boneHead, boneJaw], [new THREE.Matrix4(), new THREE.Matrix4()]), new THREE.Matrix4());
  head.add(bag);

  // ---- Inner-lip strip: rings curling from the lip boundary back to the teeth / vestibule.
  const n = LP.length, K = 7;
  // Split the loop into the two chains between the corners; the higher one is the upper lip.
  const chainA: number[] = [];
  for (let i = iMin; i !== iMax; i = (i + 1) % n) chainA.push(i);
  const meanY = (ids: number[]) => ids.reduce((a, i) => a + LP[i].y, 0) / Math.max(1, ids.length);
  const chainB: number[] = [];
  for (let i = iMax; i !== iMin; i = (i + 1) % n) chainB.push(i);
  const aUpper = meanY(chainA) > meanY(chainB);
  const sigma = new Float32Array(n);
  for (const i of chainA) sigma[i] = aUpper ? 1 : -1;
  for (const i of chainB) sigma[i] = aUpper ? -1 : 1;
  const sampler = textureSampler(input.headTexture);
  const lipFallback: [number, number, number] = input.lipColor ?? [172, 88, 92];
  const lipLum = (c: number[]) => 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
  const cMucosa = srgb([176, 74, 84]);
  const nv = n * (K + 1);
  const sPos = new Float32Array(nv * 3), sCol = new Float32Array(nv * 3), sUv = new Float32Array(nv * 2);
  const ringT = new Float32Array(nv);
  for (let i = 0; i < n; i++) {
    const p = LP[i], vi = lipLoop[i];
    const corner = sstep(0.72, 1.0, Math.abs(p.x - cx) / hw);
    const sg = sigma[i] * (1 - corner);
    const upper = sigma[i] > 0;
    const lab = (upper ? upperLabZ : lowerLabZ)(p.x);
    const D = THREE.MathUtils.clamp(p.z - lab - 0.1 * S, 0.3 * S, 1.3 * S);
    const C = (upper ? 0.85 : 0.95) * S;
    const dxEnd = Math.sign(p.x - cx) * corner * 0.4 * S;
    // Cubic Bezier: leave the edge heading back and slightly into the gap (rounded lip bead).
    const P0 = p, P1 = p.clone().add(new THREE.Vector3(0, -sg * 0.07 * S, -0.3 * D));
    const P2 = p.clone().add(new THREE.Vector3(dxEnd * 0.5, sg * C * 0.2, -D)), P3 = p.clone().add(new THREE.Vector3(dxEnd, sg * C, -D));
    let col: number[] = lipFallback;
    if (sampler) {
      const smp = sampler(input.uvs[vi * 2], input.uvs[vi * 2 + 1]);
      col = lipLum(smp) < 0.6 * lipLum(lipFallback) ? lipFallback : input.lipColor ? smp.map((v, k) => lerp(v, lipFallback[k], 0.3)) : smp;
    }
    const c0 = srgb(col);
    for (let k = 0; k <= K; k++) {
      const t = k / K, u = 1 - t, v = k * n + i;
      const q = new THREE.Vector3()
        .addScaledVector(P0, u * u * u).addScaledVector(P1, 3 * u * u * t)
        .addScaledVector(P2, 3 * u * t * t).addScaledVector(P3, t * t * t);
      sPos.set([q.x, q.y, q.z], v * 3);
      const c = c0.clone().lerp(cMucosa, sstep(0, 0.5, t));
      sCol.set([c.r, c.g, c.b], v * 3);
      sUv.set([i / n, t], v * 2);
      ringT[v] = t;
    }
  }
  const sIdx: number[] = [];
  for (let k = 0; k < K; k++) for (let i = 0; i < n; i++) {
    const a = k * n + i, b = k * n + (i + 1) % n, c = a + n, d = b + n;
    sIdx.push(a, b, d, a, d, c);
  }
  const stripGeo = new THREE.BufferGeometry();
  stripGeo.setAttribute('position', new THREE.BufferAttribute(sPos, 3));
  stripGeo.setAttribute('color', new THREE.BufferAttribute(sCol, 3));
  stripGeo.setAttribute('uv', new THREE.BufferAttribute(sUv, 2));
  stripGeo.setIndex(sIdx);
  stripGeo.computeVertexNormals();
  // Normals should face the opening: on the upper lip they point down.
  {
    const iu = chainA[Math.floor(chainA.length / 2)], vtx = 2 * n + (aUpper ? iu : chainB[Math.floor(chainB.length / 2)]);
    const ny = stripGeo.getAttribute('normal').getY(vtx);
    if (ny > 0) {
      for (let t = 0; t < sIdx.length; t += 3) [sIdx[t + 1], sIdx[t + 2]] = [sIdx[t + 2], sIdx[t + 1]];
      stripGeo.setIndex(sIdx); stripGeo.computeVertexNormals();
    }
  }
  // Morphs: the lip edge moves exactly with the face; deeper rings are anchored to the gums, so they
  // follow lip-only shapes less (jaw rotation is followed fully: the lower vestibule rides the mandible).
  stripGeo.morphAttributes.position = SHAPES.map((name, si) => {
    const src = input.morphs[si], d = new Float32Array(nv * 3);
    for (let k = 0; k <= K; k++) {
      const t = k / K, f = name === 'jawOpen' ? 1 : 1 - 0.65 * sstep(0.2, 1, t);
      for (let i = 0; i < n; i++) {
        const vi = lipLoop[i], o = (k * n + i) * 3;
        d[o] = src[vi * 3] * f; d[o + 1] = src[vi * 3 + 1] * f; d[o + 2] = src[vi * 3 + 2] * f;
      }
    }
    return new THREE.BufferAttribute(d, 3);
  });
  stripGeo.morphTargetsRelative = true;
  const stripMat = occlude(new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.4, clearcoat: 0.55, clearcoatRoughness: 0.25, side: THREE.DoubleSide }), occ, 0.15 * S);
  const strip = new THREE.Mesh(stripGeo, stripMat); strip.name = 'lipStrip';
  strip.morphTargetInfluences = SHAPES.map(() => 0);
  strip.frustumCulled = false;
  head.add(strip);
  for (const g of [head, jaw]) g.traverse(o => { if ((o as THREE.Mesh).isMesh) trackForward(o, occ); });

  return {
    head, jaw, morphMeshes: [strip],
    update(visemes, jawOpen, dt) {
      const v = (k: Viseme) => visemes[k] ?? 0;
      const target: TongueParams = {
        tip: clamp01(0.9 * v('DD') + 0.95 * v('nn') + 0.25 * v('TH') + 0.5 * v('RR') + 0.4 * v('SS') + 0.45 * v('CH')),
        back: clamp01(1.0 * v('kk') + 0.45 * v('U') + 0.3 * v('O') + 0.25 * v('RR') + 0.2 * v('CH')),
        low: clamp01(1.0 * v('aa') + 0.35 * v('O') + 0.15 * v('E')),
        fwd: clamp01(0.75 * v('I') + 0.55 * v('E') + 0.3 * v('TH') + 0.3 * v('SS') + 0.15 * v('DD')),
        out: clamp01(0.9 * v('TH')),
        groove: clamp01(0.6 * v('SS') + 0.5 * v('CH') + 0.3 * v('RR')),
      };
      const a = 1 - Math.exp(-Math.max(0, dt) * 18);
      let changed = false;
      for (const k of Object.keys(cur) as (keyof TongueParams)[]) {
        cur[k] += (target[k] - cur[k]) * a;
        if (Math.abs(cur[k] - shown[k]) > 2e-3) changed = true;
      }
      if (changed) { tongue.shape(cur); Object.assign(shown, cur); }
      occ.lambda.value = (0.78 + 0.3 * clamp01(jawOpen)) * S;
    },
    dispose() {
      for (const g of [head, jaw]) g.traverse(o => {
        const mm = o as THREE.Mesh;
        if (mm.isMesh) { mm.geometry.dispose(); (mm.material as THREE.Material).dispose(); }
      });
      bag.skeleton.dispose();
      tongueTex.dispose();
    },
  };
}
