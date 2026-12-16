// Standalone test bench for src/avatar/eyes.ts: canonical head + procedural rig + the eye module.
// URL params: yaw, pitch (deg, gaze), blink, wide, squint (0..1), view=face|L|R|both, orbit, elev (deg camera),
// dist (cm), photo=1 (iris from dev/photo/face.jpg via MediaPipe), clean=1 (hide UI), iris=r,g,b.
// window.__eyes.set({...}) changes the same parameters live; window.__eyes.ready flags the first frame.
//
// dev/photo/face.jpg: "Jill Biden official portrait headshot" (Wikimedia Commons), public domain (US government work).
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { CANON_POS, EYE_L, EYE_R, N_FACE } from '../src/face/canonical';
import { buildHead } from '../src/recon/head';
import { buildRig, SHAPES } from '../src/rig/rig';
import { loopSubdivide, seamCorners, weldNormals } from '../src/avatar/subdivide';
import { buildEyes, extractIrisTexture, type EyesBuild } from '../src/avatar/eyes';

const q = new URLSearchParams(location.search);
const num = (k: string, d: number) => (q.has(k) ? Number(q.get(k)) : d);
const P = {
  yaw: num('yaw', 0), pitch: num('pitch', 0), blink: num('blink', 0), wide: num('wide', 0), squint: num('squint', 0),
  orbit: num('orbit', 0), elev: num('elev', 0), dist: num('dist', 0), view: q.get('view') ?? 'both',
};
if (q.get('clean')) document.body.classList.add('clean');
const irisColor = (q.get('iris')?.split(',').map(Number) ?? [92, 64, 44]) as [number, number, number];

// ---- head: canonical mesh with fake iris landmarks at the eye-contour centroids
const verts = new Float32Array(478 * 3);
verts.set(CANON_POS.subarray(0, N_FACE * 3));
for (const eye of [EYE_L, EYE_R]) {
  const ids = [...new Set([...eye.upper, ...eye.lower])];
  const c = [0, 1, 2].map(k => ids.reduce((a, i) => a + CANON_POS[i * 3 + k], 0) / ids.length);
  c[2] += 0.15;
  const r = 0.585;
  const pts = [c, [c[0] + r, c[1], c[2]], [c[0], c[1] + r, c[2]], [c[0] - r, c[1], c[2]], [c[0], c[1] - r, c[2]]];
  eye.iris.forEach((li, k) => verts.set(pts[k], li * 3));
}
const head = buildHead(verts);
const rig = buildRig(head);
const sub = loopSubdivide(head.index, head.nVerts, [
  { data: head.positions, size: 3, smooth: true },
  { data: head.uvs, size: 2, smooth: false },
  ...SHAPES.map(n => ({ data: rig.deltas[n], size: 3, smooth: true })),
], seamCorners(head.positions));
const positions = sub.attrs[0], uvs = sub.attrs[1], morphs = sub.attrs.slice(2);
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
geo.setIndex(new THREE.BufferAttribute(sub.index, 1));
geo.computeVertexNormals();
weldNormals(positions, geo.getAttribute('normal').array as Float32Array);
geo.morphAttributes.position = morphs.map(m => new THREE.BufferAttribute(m, 3));
geo.morphTargetsRelative = true;

// Skin texture: flat tone + fine mottling.
const skin = document.createElement('canvas'); skin.width = 1024; skin.height = 512;
{
  const ctx = skin.getContext('2d')!;
  ctx.fillStyle = 'rgb(206,156,130)'; ctx.fillRect(0, 0, 1024, 512);
  const img = ctx.getImageData(0, 0, 1024, 512);
  for (let i = 0; i < img.data.length; i += 4) { const n = (Math.random() - 0.5) * 8; img.data[i] += n; img.data[i + 1] += n; img.data[i + 2] += n; }
  ctx.putImageData(img, 0, 0);
}
const skinTex = new THREE.CanvasTexture(skin); skinTex.colorSpace = THREE.SRGBColorSpace;
const headMesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ map: skinTex, roughness: 0.62, metalness: 0 }));
headMesh.morphTargetInfluences = SHAPES.map(() => 0);

// ---- eye-opening boundary loops in the subdivided mesh
function boundaryLoop(index: ArrayLike<number>, seed: number): number[] {
  const count = new Map<string, number>(), next = new Map<number, number>();
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3];
    const key = a < b ? `${a},${b}` : `${b},${a}`;
    count.set(key, (count.get(key) ?? 0) + 1);
  }
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3];
    if (count.get(a < b ? `${a},${b}` : `${b},${a}`) === 1) next.set(a, b);
  }
  const loop = [seed];
  for (let v = next.get(seed)!; v !== seed; v = next.get(v)!) { loop.push(v); if (loop.length > 10000) throw new Error('open loop'); }
  return loop;
}
const loopL = boundaryLoop(sub.index, EYE_L.outer), loopR = boundaryLoop(sub.index, EYE_R.outer);

// ---- scene (lights as in AvatarView)
const container = document.getElementById('view')!;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
renderer.outputColorSpace = THREE.SRGBColorSpace;
container.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x26262a);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a7a70, 1.05));
const key = new THREE.DirectionalLight(0xfff4e8, 0.85); key.position.set(25, 30, 60); scene.add(key);
const fill = new THREE.DirectionalLight(0xffffff, 0.2); fill.position.set(-40, 0, 30); scene.add(fill);
const rim = new THREE.DirectionalLight(0xc8dcff, 0.7); rim.position.set(0, 30, -60); scene.add(rim);
const camera = new THREE.PerspectiveCamera(30, 1, 0.5, 2000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const headGroup = new THREE.Group(); scene.add(headGroup);
headGroup.add(headMesh);

let eyes: EyesBuild | null = null;
function build(irisL: HTMLCanvasElement | null, irisR: HTMLCanvasElement | null) {
  if (eyes) { headGroup.remove(eyes.eyeL, eyes.eyeR, eyes.static); eyes.dispose(); }
  eyes = buildEyes({
    rigL: head.eyeL, rigR: head.eyeR, irisL, irisR, irisColor, scleraColor: [226, 216, 206], scale: head.radii[1] / 11,
    positions, uvs, morphs, loopL, loopR, headTexture: skinTex,
  });
  for (const m of eyes.morphMeshes) m.morphTargetInfluences = headMesh.morphTargetInfluences;
  headGroup.add(eyes.eyeL, eyes.eyeR, eyes.static);
  // debug: hide=rim,lash,car,ball,skin
  const hide = (q.get('hide') ?? '').split(',');
  eyes.morphMeshes.forEach((m, i) => { m.visible = !hide.includes(['rim', 'lash', 'car'][i % 3]); });
  for (const g of [eyes.eyeL, eyes.eyeR]) g.visible = !hide.includes('ball');
  headMesh.visible = !hide.includes('skin');
  const tex = document.getElementById('tex')!;
  tex.querySelectorAll('.built').forEach(e => e.remove());
  for (const g of [eyes.eyeR, eyes.eyeL]) { const c = g.userData.irisCanvas as HTMLCanvasElement; c.classList.add('built'); tex.appendChild(c); }
  apply();
}

function apply() {
  const inf = headMesh.morphTargetInfluences!;
  inf.fill(0);
  const set = (n: string, v: number) => { inf[SHAPES.indexOf(n as typeof SHAPES[number])] = v; };
  for (const sd of ['L', 'R']) { set('eyeBlink' + sd, P.blink); set('eyeWide' + sd, P.wide); set('eyeSquint' + sd, P.squint); }
  if (eyes) for (const e of [eyes.eyeL, eyes.eyeR]) e.rotation.set((-P.pitch * Math.PI) / 180, (P.yaw * Math.PI) / 180, 0, 'YXZ');
  const tgt = P.view === 'L' ? new THREE.Vector3(...head.eyeL.center) : P.view === 'R' ? new THREE.Vector3(...head.eyeR.center)
    : P.view === 'both' ? new THREE.Vector3(0, head.eyeL.center[1], head.eyeL.center[2]) : new THREE.Vector3(0, 1, 2);
  const dist = P.dist || (P.view === 'face' ? 62 : P.view === 'both' ? 22 : 9);
  const az = (P.orbit * Math.PI) / 180, el = (P.elev * Math.PI) / 180;
  controls.target.copy(tgt);
  camera.position.set(tgt.x + dist * Math.sin(az) * Math.cos(el), tgt.y + dist * Math.sin(el), tgt.z + dist * Math.cos(az) * Math.cos(el));
  controls.update();
}

// ---- UI
const ui = document.getElementById('ui')!;
for (const [k, lo, hi, st] of [['yaw', -30, 30, 1], ['pitch', -25, 25, 1], ['blink', 0, 1, 0.01], ['wide', 0, 1, 0.01], ['squint', 0, 1, 0.01], ['orbit', -80, 80, 1], ['elev', -40, 40, 1]] as const) {
  const l = document.createElement('label'); l.textContent = k + ' ';
  const r = document.createElement('input'); r.type = 'range'; r.min = String(lo); r.max = String(hi); r.step = String(st); r.value = String(P[k]);
  r.oninput = () => { P[k] = Number(r.value); apply(); };
  l.appendChild(r); ui.appendChild(l);
}
const sel = document.createElement('select');
for (const v of ['both', 'L', 'R', 'face']) { const o = document.createElement('option'); o.value = o.textContent = v; o.selected = v === P.view; sel.appendChild(o); }
sel.onchange = () => { P.view = sel.value; P.dist = 0; apply(); };
ui.appendChild(sel);

function resize() {
  const w = container.clientWidth, h = container.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize); resize();
const api = { ready: false, set(p: Partial<typeof P>) { Object.assign(P, p); apply(); }, error: '' };
(window as unknown as { __eyes: typeof api }).__eyes = api;
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

// ---- photo iris
async function photoIris() {
  const img = new Image(); img.src = new URL('./photo/face.jpg', import.meta.url).href;
  await img.decode();
  const cv = document.createElement('canvas'); cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  cv.getContext('2d')!.drawImage(img, 0, 0);
  const fs = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
  const fl = await FaceLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1 });
  const res = fl.detect(cv); fl.close();
  if (!res.faceLandmarks.length) throw new Error('no face in photo');
  const lm = new Float32Array(res.faceLandmarks[0].flatMap(p => [p.x, p.y, p.z]));
  (window as unknown as { __photo: unknown }).__photo = { cv, lm };
  const tex = document.getElementById('tex')!;
  const out: Record<string, HTMLCanvasElement | null> = {};
  for (const side of ['R', 'L'] as const) {
    const eye = side === 'L' ? EYE_L : EYE_R;
    const cx = lm[eye.iris[0] * 3] * cv.width, cy = lm[eye.iris[0] * 3 + 1] * cv.height;
    const crop = document.createElement('canvas'); crop.width = crop.height = 256;
    const half = Math.hypot((lm[eye.iris[1] * 3] - lm[eye.iris[0] * 3]) * cv.width, (lm[eye.iris[1] * 3 + 1] - lm[eye.iris[0] * 3 + 1]) * cv.height) * 2.2;
    const cctx = crop.getContext('2d')!;
    cctx.drawImage(cv, cx - half, cy - half, half * 2, half * 2, 0, 0, 256, 256);
    // overlay: iris landmarks (green) and lid contour (yellow)
    const toC = (i: number): [number, number] => [((lm[i * 3] * cv.width - cx) / half) * 128 + 128, ((lm[i * 3 + 1] * cv.height - cy) / half) * 128 + 128];
    cctx.fillStyle = '#0f0'; for (const i of eye.iris) { const [x, y] = toC(i); cctx.fillRect(x - 2, y - 2, 4, 4); }
    cctx.strokeStyle = '#ff0'; cctx.beginPath(); [...eye.upper, ...[...eye.lower].reverse()].forEach((i, k) => { const [x, y] = toC(i); if (k) cctx.lineTo(x, y); else cctx.moveTo(x, y); }); cctx.stroke();
    tex.appendChild(crop);
    out[side] = extractIrisTexture(cv, lm, cv.width, cv.height, side, 256);
    if (out[side]) tex.appendChild(out[side]!);
  }
  return out;
}

(async () => {
  try {
    if (q.get('photo')) { const o = await photoIris(); build(o.L, o.R); }
    else build(null, null);
  } catch (e) { api.error = String(e); console.error(e); build(null, null); }
  requestAnimationFrame(() => requestAnimationFrame(() => { api.ready = true; }));
})();
