// 3D ears: a parametric ear (helix rim, antihelix, concha bowl, lobe) placed and sized from the side photos
// (see recon/ears.ts) and textured by projecting the side photo that saw it best.
import * as THREE from 'three';

type V3 = [number, number, number];

/** Side-view ear outline, normalized: u = backward (root at -0.5), v = up. Clockwise from the top of the root. */
const OUTLINE: [number, number][] = [
  [-0.3, 0.42], [-0.05, 0.5], [0.25, 0.45], [0.45, 0.25], [0.5, 0], [0.42, -0.22], [0.25, -0.35],
  [0.12, -0.45], [-0.05, -0.5], [-0.25, -0.43], [-0.42, -0.25], [-0.5, 0], [-0.45, 0.25],
];
const N_ANG = 64, N_RING = 12;
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Closed Catmull-Rom through OUTLINE, n samples. */
export function earOutline(n = N_ANG): [number, number][] {
  const out: [number, number][] = [], m = OUTLINE.length;
  for (let k = 0; k < n; k++) {
    const f = (k / n) * m, i = Math.floor(f), t = f - i;
    const p = [-1, 0, 1, 2].map(o => OUTLINE[(i + o + m) % m]);
    const cr = (a: number, b: number, c: number, d: number) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t * t * t);
    out.push([cr(p[0][0], p[1][0], p[2][0], p[3][0]), cr(p[0][1], p[1][1], p[2][1], p[3][1])]);
  }
  return out;
}

export interface EarParams { side: 1 | -1; center: V3; width: number; height: number; protrusionDeg: number; scale: number }

/** Ear local axes in the head frame: lateral (out), up (tilted back ~15°), back. */
export function earAxes(side: 1 | -1) {
  const tilt = (15 * Math.PI) / 180;
  const L = new THREE.Vector3(side, 0, 0), U = new THREE.Vector3(0, Math.cos(tilt), -Math.sin(tilt));
  const B = new THREE.Vector3(0, -Math.sin(tilt), -Math.cos(tilt));
  return { L, U, B };
}

/**
 * Lateral offset (cm, outward from the head surface) of the ear surface at template (u, v), ring r.
 * The upper/back ear stands free; the lobe and the front edge lie on the head and dive into it at their edge,
 * so those borders (where the photo can't tell ear skin from cheek/neck skin) never show a cut.
 */
export function earLift(p: EarParams, u: number, v: number, r: number, back = false) {
  const s = p.scale;
  const free = smooth(-0.45, 0.05, v); // 0 at the lobe .. 1 from mid-ear up
  const prot = Math.tan((p.protrusionDeg * Math.PI) / 180) * (u + 0.5) * p.width * (0.15 + 0.85 * free);
  // Mesh is grown past the real ear (GROW in recon/ears.ts), so features sit at r/1.2 of the template.
  const relief = (0.16 * s * Math.exp(-(((r - 0.76) / 0.08) ** 2)) // helix rim
    + 0.08 * s * Math.exp(-(((r - 0.52) / 0.08) ** 2)) * smooth(-0.6, 0.1, v)) * (0.3 + 0.7 * free) // antihelix
    - 0.35 * s * (1 - smooth(0, 0.46, r)) ** 2; // concha bowl
  const rootSink = -0.9 * s * (1 - smooth(-0.5, -0.2, u)); // front edge dives into the head
  const lobeSink = -0.7 * s * smooth(0.8, 1, r) * (1 - smooth(-0.4, -0.2, v)); // lobe edge too
  return prot + relief + rootSink + lobeSink - (back ? 0.14 * s * (0.5 + 0.5 * smooth(0.4, 0.9, r)) + Math.max(0, -relief) : 0);
}

/** Surface point at normalized (u, v), ring fraction r (0 centre .. 1 rim); `back` = rear face of the ear. */
export function earPoint(p: EarParams, u: number, v: number, r: number, back = false) {
  const { L, U, B } = earAxes(p.side);
  return new THREE.Vector3(...p.center).addScaledVector(B, u * p.width).addScaledVector(U, v * p.height).addScaledVector(L, earLift(p, u, v, r, back));
}

/** Ear mesh; `project` maps a head-frame point to texture uv (the side photo crop). */
export function buildEar(p: EarParams, tex: THREE.Texture, project: (q: THREE.Vector3) => [number, number]) {
  const ol = earOutline(N_ANG), c: [number, number] = [0.05, 0.02];
  const pos: number[] = [], uv: number[] = [], col: number[] = [], idx: number[] = [];
  for (const back of [false, true]) {
    const base = pos.length / 3;
    for (let ri = 0; ri <= N_RING; ri++) {
      const r = ri / N_RING;
      for (let a = 0; a < N_ANG; a++) {
        const u = c[0] + (ol[a][0] - c[0]) * r, v = c[1] + (ol[a][1] - c[1]) * r;
        const q = earPoint(p, u, v, r, back);
        // Texture: the photo only shows the front face, and its outermost rim may graze hair or background. Pull
        // rim lookups slightly inward; the rear face takes the front's skin at the same spot (never the hair behind).
        // Texture (and alpha = the real ear outline) comes from the photo of the front face; the rear face reuses the
        // front's lookup at the same spot so both faces are cut identically and the back never shows the hair behind.
        pos.push(q.x, q.y, q.z); uv.push(...project(back ? earPoint(p, u, v, r) : q));
        const shade = back ? 0.88 : 1 - 0.35 * (1 - smooth(0, 0.5, r)); // rear face and concha depth are darker
        col.push(shade, shade, shade);
      }
    }
    for (let ri = 0; ri < N_RING; ri++) for (let a = 0; a < N_ANG; a++) {
      const i0 = base + ri * N_ANG + a, i1 = base + ri * N_ANG + ((a + 1) % N_ANG), i2 = i0 + N_ANG, i3 = i1 + N_ANG;
      if (back) idx.push(i0, i1, i2, i1, i3, i2); else idx.push(i0, i2, i1, i1, i2, i3);
    }
  }
  // Rim wall joining the outer rings of the two faces.
  const fr = N_RING * N_ANG, bk = (N_RING + 1) * N_ANG + N_RING * N_ANG;
  for (let a = 0; a < N_ANG; a++) {
    const f0 = fr + a, f1 = fr + ((a + 1) % N_ANG), b0 = bk + a, b1 = bk + ((a + 1) % N_ANG);
    idx.push(f0, f1, b0, f1, b1, b0);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  geo.setIndex(idx);
  geo.computeVertexNormals();
  // Winding was chosen for side = +1; mirror for the other ear.
  if (p.side < 0) { const ix = geo.getIndex()!.array as Uint32Array | Uint16Array; for (let t = 0; t < ix.length; t += 3) [ix[t + 1], ix[t + 2]] = [ix[t + 2], ix[t + 1]]; geo.computeVertexNormals(); }
  const mat = new THREE.MeshPhysicalMaterial({ map: tex, alphaTest: 0.5, vertexColors: true, roughness: 0.6, specularIntensity: 0.3, sheen: 0.3, sheenRoughness: 0.55, sheenColor: new THREE.Color(0xffd2c2), side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = p.side > 0 ? 'earL' : 'earR';
  return mesh;
}
