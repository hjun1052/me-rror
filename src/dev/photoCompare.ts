// Dev check: render the avatar from the exact camera pose of real keyframes and compare with the photo.
// Reports head-silhouette IoU (hair + face vs rendered head) and face-skin colour ratio (render / photo),
// plus side-by-side images. This measures "does it look like the input", which ground truth can't on real people.
import * as THREE from 'three';
import { N_FACE } from '../face/canonical';
import { createSegmenter } from '../face/tracker';
import { focalPx, poseFor, unproject } from '../recon/fuse';
import { vertexNormals } from '../recon/math';
import type { KeyFrame } from '../recon/scanner';
import { Avatar, addLights } from '../avatar/avatar';

export async function photoCompare(avatar: Avatar, keyframes: KeyFrame[], maxViews = 3) {
  const d = avatar.data, hfov = d.stats.hfov!;
  const views = [...keyframes].sort((a, b) => Math.hypot(a.frame.yaw, a.frame.pitch) - Math.hypot(b.frame.yaw, b.frame.pitch));
  // Frontal + the most turned views to each side.
  const pick = [views[0], views.reduce((a, b) => (b.frame.yaw > a.frame.yaw ? b : a)), views.reduce((a, b) => (b.frame.yaw < a.frame.yaw ? b : a))].slice(0, maxViews);
  const seg = await createSegmenter();
  const head = avatar.headMesh;
  const fn = vertexNormals(head.positions, head.index, head.nVerts).subarray(0, N_FACE * 3);
  const results = [];
  avatar.headOnly(true);
  for (const k of pick) {
    const { w, h } = k.frame, focal = focalPx(w, hfov);
    const T = poseFor(d.verts, unproject(k.frame, focal), fn);
    // Head frame -> OpenCV camera (x right, y down, z fwd) -> three camera (y up, z back).
    const R = T.R, s = T.s;
    const M = new THREE.Matrix4().set(
      s * R[0], s * R[1], s * R[2], T.t[0],
      -s * R[3], -s * R[4], -s * R[5], -T.t[1],
      -s * R[6], -s * R[7], -s * R[8], -T.t[2],
      0, 0, 0, 1);
    const scene = new THREE.Scene(); addLights(scene);
    const parent = avatar.root.parent;
    const prevM = avatar.root.matrix.clone(), prevAuto = avatar.root.matrixAutoUpdate;
    const torso = avatar.root.getObjectByName('torso'); if (torso) torso.visible = false;
    avatar.root.matrixAutoUpdate = false; avatar.root.matrix.copy(M);
    scene.add(avatar.root); avatar.root.updateMatrixWorld(true);
    const cam = new THREE.PerspectiveCamera((2 * Math.atan(h / 2 / focal) * 180) / Math.PI, w / h, 1, 1000);
    const r = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true, stencil: true });
    r.setSize(w, h, false); r.outputColorSpace = THREE.SRGBColorSpace; r.setClearColor(0, 0);
    r.render(scene, cam);
    const out = document.createElement('canvas'); out.width = w; out.height = h;
    const octx = out.getContext('2d', { willReadFrequently: true })!; octx.drawImage(r.domElement, 0, 0);
    r.dispose(); r.forceContextLoss();
    scene.remove(avatar.root); parent?.add(avatar.root);
    avatar.root.matrix.copy(prevM); avatar.root.matrixAutoUpdate = prevAuto; if (torso) torso.visible = true;

    const ren = octx.getImageData(0, 0, w, h).data;
    const pho = k.image.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, w, h).data;
    const m = seg.segment(k.image);
    const chinY = k.frame.lm[152 * 3 + 1] * h;
    let inter = 0, uni = 0, n = 0, nh = 0; const sr = [0, 0, 0], sp = [0, 0, 0], hr = [0, 0, 0], hp = [0, 0, 0];
    for (let y = 0; y < Math.min(h, chinY); y++) for (let x = 0; x < w; x++) {
      const c = m.mask[Math.floor((y / h) * m.h) * m.w + Math.floor((x / w) * m.w)];
      const i = (y * w + x) * 4, a = ren[i + 3] > 128, b = c === 1 || c === 3;
      if (a && b) inter++; if (a || b) uni++;
      if (a && c === 1) { nh++; for (let ch = 0; ch < 3; ch++) { hr[ch] += ren[i + ch]; hp[ch] += pho[i + ch]; } }
      if (a && c === 3) { n++; for (let ch = 0; ch < 3; ch++) { sr[ch] += ren[i + ch]; sp[ch] += pho[i + ch]; } }
    }
    // Overlay: photo with the render's outline (green) and the photo's head mask outline (red) for shape checks.
    const ov = document.createElement('canvas'); ov.width = w; ov.height = h;
    const ovx = ov.getContext('2d')!; ovx.drawImage(k.image, 0, 0); ovx.globalAlpha = 0.45; ovx.drawImage(out, 0, 0); ovx.globalAlpha = 1;
    const oid = ovx.getImageData(0, 0, w, h);
    const inR = (x: number, y: number) => ren[(y * w + x) * 4 + 3] > 128;
    const inP = (x: number, y: number) => { const c = m.mask[Math.floor((y / h) * m.h) * m.w + Math.floor((x / w) * m.w)]; return c === 1 || c === 3 || c === 2; };
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const o = (y * w + x) * 4;
      if (inR(x, y) !== inR(x + 1, y) || inR(x, y) !== inR(x, y + 1)) oid.data.set([0, 255, 0, 255], o);
      else if (inP(x, y) !== inP(x + 1, y) || inP(x, y) !== inP(x, y + 1)) oid.data.set([255, 0, 0, 255], o);
    }
    ovx.putImageData(oid, 0, 0);
    const side = document.createElement('canvas'); side.width = w * 2; side.height = h;
    const sctx = side.getContext('2d')!; sctx.drawImage(k.image, 0, 0); sctx.fillStyle = '#222'; sctx.fillRect(w, 0, w, h); sctx.drawImage(out, w, 0);
    results.push({
      yaw: +k.frame.yaw.toFixed(1), pitch: +k.frame.pitch.toFixed(1),
      iou: +(inter / Math.max(1, uni)).toFixed(3),
      colorRatio: sr.map((v, ch) => +(v / Math.max(1, sp[ch])).toFixed(3)),
      photoRGB: sp.map(v => Math.round(v / Math.max(1, n))), renderRGB: sr.map(v => Math.round(v / Math.max(1, n))),
      hairPhotoRGB: hp.map(v => Math.round(v / Math.max(1, nh))), hairRenderRGB: hr.map(v => Math.round(v / Math.max(1, nh))),
      image: side.toDataURL('image/jpeg', 0.85), overlay: ov.toDataURL('image/jpeg', 0.9),
    });
  }
  seg.close();
  avatar.headOnly(false);
  return results;
}
