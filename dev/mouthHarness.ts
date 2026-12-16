// Standalone mouth-interior harness: canonical head + rig + subdivision (as in Avatar) + buildMouth.
// URL params: jaw=0..1 (overrides viseme jaw), vis=aa:1,DD:0.5, yaw/pitch (deg), dist (cm), bg=hex, shot=1 (hide UI).
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { CANON_POS, CANON_UV, EYE_L, EYE_R, LIPS, N_FACE, N_LM } from '../src/face/canonical';
import { buildHead } from '../src/recon/head';
import { buildRig, SHAPES, type ShapeWeights } from '../src/rig/rig';
import { loopSubdivide, seamCorners, weldNormals } from '../src/avatar/subdivide';
import { buildMouth, findLipLoop } from '../src/avatar/mouth';
import type { Viseme } from '../src/types';

// Copy of animator.ts VISEME_SHAPES (not exported there).
const VISEME_SHAPES: Partial<Record<Viseme, ShapeWeights>> = {
  PP: { mouthClose: 0.9, jawOpen: 0.06 },
  FF: { mouthRollLower: 0.6, upperLipUp: 0.2, jawOpen: 0.1 },
  TH: { jawOpen: 0.15, mouthStretch: 0.1 },
  DD: { jawOpen: 0.22, mouthStretch: 0.12 },
  kk: { jawOpen: 0.26, mouthStretch: 0.15 },
  CH: { jawOpen: 0.15, mouthFunnel: 0.45, mouthPucker: 0.2 },
  SS: { jawOpen: 0.08, mouthStretch: 0.35 },
  nn: { jawOpen: 0.15, mouthStretch: 0.08 },
  RR: { jawOpen: 0.16, mouthFunnel: 0.3 },
  aa: { jawOpen: 0.62, mouthStretch: 0.08, lowerLipDown: 0.2 },
  E: { jawOpen: 0.36, mouthStretch: 0.38, upperLipUp: 0.1 },
  I: { jawOpen: 0.18, mouthStretch: 0.55, upperLipUp: 0.08 },
  O: { jawOpen: 0.4, mouthFunnel: 0.65, mouthPucker: 0.15 },
  U: { jawOpen: 0.14, mouthPucker: 0.85, mouthFunnel: 0.2 },
};
const UI_VIS: Viseme[] = ['aa', 'O', 'U', 'I', 'E', 'PP', 'DD', 'kk', 'TH', 'SS'];

const q = new URLSearchParams(location.search);
if (q.get('shot')) document.body.classList.add('shot');
const state = {
  jaw: q.has('jaw') ? +q.get('jaw')! : NaN,
  vis: Object.fromEntries((q.get('vis') ?? '').split(',').filter(Boolean).map(s => { const [k, v] = s.split(':'); return [k, +(v ?? 1)]; })) as Partial<Record<Viseme, number>>,
  smile: +(q.get('smile') ?? 0),
  yaw: +(q.get('yaw') ?? 0), pitch: +(q.get('pitch') ?? 0), dist: +(q.get('dist') ?? 20),
};

// ---- Head from the canonical mesh (iris points = eye-contour centroids).
const verts = new Float32Array(N_LM * 3);
verts.set(CANON_POS.subarray(0, N_FACE * 3));
for (const eye of [EYE_R, EYE_L]) {
  const ids = [...eye.upper, ...eye.lower];
  const c = [0, 1, 2].map(k => ids.reduce((a, i) => a + CANON_POS[i * 3 + k], 0) / ids.length);
  const off = [[0, 0], [0.55, 0], [0, 0.55], [-0.55, 0], [0, -0.55]];
  eye.iris.forEach((ii, k) => verts.set([c[0] + off[k][0], c[1] + off[k][1], c[2] + 0.2], ii * 3));
}
const head = buildHead(verts);
const rig = buildRig(head);
const sub = loopSubdivide(head.index, head.nVerts, [
  { data: head.positions, size: 3, smooth: true },
  { data: head.uvs, size: 2, smooth: false },
  ...SHAPES.map(n => ({ data: rig.deltas[n], size: 3, smooth: true })),
], seamCorners(head.positions));
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(sub.attrs[0], 3));
geo.setAttribute('uv', new THREE.BufferAttribute(sub.attrs[1], 2));
geo.setIndex(new THREE.BufferAttribute(sub.index, 1));
geo.computeVertexNormals();
weldNormals(sub.attrs[0], geo.getAttribute('normal').array as Float32Array);
geo.morphAttributes.position = SHAPES.map((_, i) => new THREE.BufferAttribute(sub.attrs[i + 2], 3));
geo.morphTargetsRelative = true;

// ---- Skin atlas with painted lips.
function skinTexture() {
  const W = 1024, cv = document.createElement('canvas'); cv.width = cv.height = W;
  const ctx = cv.getContext('2d')!;
  ctx.fillStyle = 'rgb(222,178,154)'; ctx.fillRect(0, 0, W, W);
  const uvp = (i: number): [number, number] => [CANON_UV[i * 2] * 0.5 * W, (1 - CANON_UV[i * 2 + 1]) * W];
  const poly = (ids: number[]) => { ctx.beginPath(); ids.forEach((i, k) => { const [x, y] = uvp(i); if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); }); ctx.closePath(); ctx.fill(); };
  ctx.filter = 'blur(2px)';
  ctx.fillStyle = 'rgb(184,104,104)';
  poly([...LIPS.outerUpper, ...[...LIPS.innerUpper].reverse()]);
  poly([...LIPS.outerLower, ...[...LIPS.innerLower].reverse()]);
  const t = new THREE.CanvasTexture(cv); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}
const skinTex = skinTexture();
const skin = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map: skinTex, roughness: 0.62, metalness: 0 }));
skin.morphTargetInfluences = SHAPES.map(() => 0);

const lipLoop = findLipLoop(sub.index, sub.attrs[0], head.mouth.center);
const mouth = buildMouth({
  mouth: head.mouth, jawPivot: head.jawPivot, scale: head.radii[1] / 11,
  positions: sub.attrs[0], uvs: sub.attrs[1], morphs: SHAPES.map((_, i) => sub.attrs[i + 2]),
  lipLoop, headTexture: skinTex,
});

// ---- Scene graph like Avatar: inner (head space) / jaw group rotating about the pivot.
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.getElementById('view')!.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(q.get('bg') ? '#' + q.get('bg') : '#8d939c');
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a7a70, 1.05));
const key = new THREE.DirectionalLight(0xfff4e8, 0.85); key.position.set(25, 30, 60); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.2); fill.position.set(-40, 0, 30); scene.add(fill);
const rim = new THREE.DirectionalLight(0xc8dcff, 0.7); rim.position.set(0, 30, -60); scene.add(rim);

const inner = new THREE.Group(); scene.add(inner);
inner.add(skin, mouth.head);
for (const m of mouth.morphMeshes) { m.morphTargetInfluences = skin.morphTargetInfluences; inner.add(m); }
const jawG = new THREE.Group(); jawG.position.fromArray(head.jawPivot);
const jawInner = new THREE.Group(); jawInner.position.fromArray(head.jawPivot).negate();
jawG.add(jawInner); inner.add(jawG); jawInner.add(mouth.jaw);

// cut=1: hide skin, lip strip and cavity to inspect teeth/tongue anatomy.
// hide=name,name: hide named parts (oralCavity, lipStrip, upperGum, lowerGum, upperTeeth, lowerTeeth, tongue).
for (const n of (q.get('hide') ?? '').split(',').filter(Boolean)) scene.traverse(o => { if (o.name === n) o.visible = false; });
// cut=2: sagittal section (everything clipped at the midline, x > 0 removed), view with yaw=90.
if (q.get('cut') === '2') {
  renderer.clippingPlanes = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), head.mouth.center[0] + 0.02)];
  scene.traverse(o => { const m = o as THREE.Mesh; if (m.isMesh) (m.material as THREE.Material).side = THREE.DoubleSide; });
}
else if (q.get('cut')) { skin.visible = false; scene.traverse(o => { if (o.name === 'lipStrip' || o.name === 'oralCavity') o.visible = false; }); }
const camera = new THREE.PerspectiveCamera(30, 1, 0.5, 500);
const target = new THREE.Vector3().fromArray(head.mouth.center).add(new THREE.Vector3(0, -0.3, 0));
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.copy(target);
function placeCamera() {
  const y = THREE.MathUtils.degToRad(state.yaw), p = THREE.MathUtils.degToRad(state.pitch);
  camera.position.copy(target).add(new THREE.Vector3(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)).multiplyScalar(state.dist));
  camera.lookAt(target); controls.update();
}

function weights(): { w: ShapeWeights; jaw: number } {
  const w: ShapeWeights = {};
  for (const [v, a] of Object.entries(state.vis)) for (const [s, x] of Object.entries(VISEME_SHAPES[v as Viseme] ?? {}))
    w[s as keyof ShapeWeights] = (w[s as keyof ShapeWeights] ?? 0) + (x as number) * (a as number);
  if (state.smile) { w.mouthSmileL = state.smile; w.mouthSmileR = state.smile; }
  if (!Number.isNaN(state.jaw)) w.jawOpen = state.jaw;
  return { w, jaw: w.jawOpen ?? 0 };
}
function apply(dt: number) {
  const { w, jaw } = weights();
  SHAPES.forEach((n, i) => { skin.morphTargetInfluences![i] = w[n] ?? 0; });
  jawG.rotation.x = rig.jawMaxAngle * jaw;
  mouth.update(state.vis, jaw, dt);
}

function resize() {
  renderer.setSize(innerWidth, innerHeight); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
}
addEventListener('resize', resize); resize();
placeCamera();
apply(1); apply(1);
let last = performance.now();
renderer.setAnimationLoop(() => {
  const now = performance.now(), dt = Math.min(0.05, (now - last) / 1000); last = now;
  apply(dt); controls.update(); renderer.render(scene, camera);
});

// ---- Controls
const panel = document.getElementById('panel')!;
const slider = (name: string, min: number, max: number, step: number, get: () => number, set: (v: number) => void) => {
  const l = document.createElement('label');
  const out = document.createElement('span');
  const i = Object.assign(document.createElement('input'), { type: 'range', min, max, step, value: String(get()) });
  out.textContent = get().toFixed(2);
  i.oninput = () => { set(+i.value); out.textContent = (+i.value).toFixed(2); };
  l.append(name, i, out); panel.append(l);
};
slider('jaw', -0.01, 1, 0.01, () => (Number.isNaN(state.jaw) ? -0.01 : state.jaw), v => { state.jaw = v < 0 ? NaN : v; });
for (const v of UI_VIS) slider(v, 0, 1, 0.01, () => state.vis[v] ?? 0, x => { state.vis[v] = x; });
slider('smile', 0, 1, 0.01, () => state.smile, v => { state.smile = v; });
slider('yaw', -60, 60, 1, () => state.yaw, v => { state.yaw = v; placeCamera(); });
slider('pitch', -45, 45, 1, () => state.pitch, v => { state.pitch = v; placeCamera(); });
slider('dist', 8, 60, 0.5, () => state.dist, v => { state.dist = v; placeCamera(); });

// ---- Penetration check: generalized winding number of mouth-part vertices w.r.t. the morphed head mesh.
// Inside the head ~1 (a bit less near the mouth hole), outside ~0. Reports vertices with winding < 0.4.
function check(jawList = [0, 0.5, 1], extra: Partial<Record<Viseme, number>> = {}) {
  const out: Record<string, unknown> = {};
  const P = sub.attrs[0], idx = sub.index;
  const vis0 = state.vis; state.vis = extra;
  for (const jv of jawList) {
    state.jaw = jv; apply(1);
    const inf = skin.morphTargetInfluences!;
    const V = new Float32Array(P.length);
    for (let i = 0; i < P.length; i++) { let v = P[i]; SHAPES.forEach((_, s) => { if (inf[s]) v += sub.attrs[s + 2][i] * inf[s]; }); V[i] = v; }
    const wind = (x: number, y: number, z: number) => {
      let w = 0;
      for (let t = 0; t < idx.length; t += 3) {
        const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
        const ax = V[a] - x, ay = V[a + 1] - y, az = V[a + 2] - z, bx = V[b] - x, by = V[b + 1] - y, bz = V[b + 2] - z, cx = V[c] - x, cy = V[c + 1] - y, cz = V[c + 2] - z;
        const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz), lc = Math.hypot(cx, cy, cz);
        const det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
        const den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb;
        w += 2 * Math.atan2(det, den);
      }
      return Math.abs(w / (4 * Math.PI));
    };
    scene.updateMatrixWorld(true);
    const res: Record<string, string> = {};
    const tmp = new THREE.Vector3();
    const inv = new THREE.Matrix4().copy(inner.matrixWorld).invert();
    const meshes: THREE.Mesh[] = [];
    scene.traverse(o => { const m = o as THREE.Mesh; if (m.isMesh && m !== skin) meshes.push(m); });
    for (const m of meshes) {
      const g = m.geometry, pa = g.getAttribute('position');
      let bad = 0, minW = Infinity; let where = '';
      const step = Math.max(1, Math.floor(pa.count / 500));
      for (let i = 0; i < pa.count; i += step) {
        const v = new THREE.Vector3().fromBufferAttribute(pa, i);
        if ((m as THREE.SkinnedMesh).isSkinnedMesh) (m as THREE.SkinnedMesh).applyBoneTransform(i, v);
        else if (m.morphTargetInfluences && g.morphAttributes.position) {
          if (g.getAttribute('uv').getY(i) === 0) continue; // strip ring 0 is the skin edge itself
          g.morphAttributes.position.forEach((ma, s) => { const w = inf[s]; if (w) v.add(tmp.fromBufferAttribute(ma, i).multiplyScalar(w)); });
        }
        v.applyMatrix4(m.matrixWorld).applyMatrix4(inv);
        const w = wind(v.x, v.y, v.z);
        if (w < 0.4) { bad++; if (w < minW) { minW = w; where = v.toArray().map(x => x.toFixed(2)).join(','); } }
      }
      res[m.name || m.type] = bad ? `${bad} OUT (min ${minW.toFixed(2)} at ${where})` : 'ok';
    }
    out[`jaw ${jv}`] = res;
  }
  state.vis = vis0;
  return out;
}
Object.assign(window, { __renderer: renderer, __scene: scene, __check: check, __state: state, __apply: apply, __ready: true, __place: placeCamera });
