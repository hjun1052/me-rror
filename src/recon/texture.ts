// Multi-view texture baking on the GPU.
// For each keyframe: render a depth map from that camera (for occlusion, e.g. the nose hiding a cheek),
// then rasterize the mesh in UV space, project every texel into the photo and accumulate
// colour * weight, weight = facing^4 * frame quality * person-mask * border fade.
// Face vertices project to the landmark positions MediaPipe measured in THAT frame, so the photo
// registers exactly on eyes/lips; shell vertices project through the fused pose.
import * as THREE from 'three';
import { N_FACE } from '../face/canonical';
import type { FaceFrame } from '../face/tracker';
import { unproject, poseFor } from './fuse';
import type { HeadMesh } from './head';
import type { RenderMesh } from './renderMesh';
import { weldNormals } from '../avatar/subdivide';
import { applySim, mulV, smoothstep, vertexNormals } from './math';

export const ATLAS_W = 4096, ATLAS_H = 2048;

export interface BakeView { frame: FaceFrame; quality: number; image: HTMLCanvasElement; mask?: { mask: Uint8Array; w: number; h: number } }
export interface BakeResult { canvas: HTMLCanvasElement; coverage: HTMLCanvasElement; observedFraction: number }

const depthMat = new THREE.ShaderMaterial({
  uniforms: { size: { value: new THREE.Vector2() }, zNear: { value: 0 }, zFar: { value: 1 } },
  vertexShader: /* glsl */`
    attribute vec3 imgPos; uniform vec2 size; uniform float zNear, zFar; varying float vD;
    void main(){ vD = imgPos.z;
      gl_Position = vec4(imgPos.x/size.x*2.-1., 1.-imgPos.y/size.y*2., (imgPos.z-zNear)/(zFar-zNear)*2.-1., 1.); }`,
  fragmentShader: /* glsl */`uniform float zNear, zFar; varying float vD;
    void main(){ gl_FragColor = vec4((vD - zNear)/(zFar - zNear), 0., 0., 1.); }`,
  side: THREE.DoubleSide,
});

const uvMat = new THREE.ShaderMaterial({
  uniforms: {
    size: { value: new THREE.Vector2() }, focal: { value: 1 }, quality: { value: 1 }, hasMask: { value: 0 },
    zNear: { value: 0 }, zFar: { value: 1 }, gain: { value: new THREE.Vector3(1, 1, 1) },
    frameTex: { value: null }, depthTex: { value: null }, maskTex: { value: null },
  },
  vertexShader: /* glsl */`
    attribute vec3 imgPos; attribute vec3 nCam; varying vec3 vImg; varying vec3 vN;
    void main(){ vImg = imgPos; vN = nCam; gl_Position = vec4(uv*2.-1., 0., 1.); }`,
  fragmentShader: /* glsl */`
    uniform sampler2D frameTex, depthTex, maskTex; uniform vec2 size; uniform float focal, quality, hasMask, zNear, zFar; uniform vec3 gain;
    varying vec3 vImg; varying vec3 vN;
    void main(){
      vec2 p = vImg.xy / size;
      if (p.x < 0. || p.x > 1. || p.y < 0. || p.y > 1.) discard;
      vec3 view = normalize(vec3((vImg.x - size.x*.5)/focal, (vImg.y - size.y*.5)/focal, 1.));
      float facing = -dot(normalize(vN), view);
      if (facing <= 0.05) discard;
      float d0 = texture2D(depthTex, vec2(p.x, 1.-p.y)).r;
      if ((vImg.z - zNear)/(zFar - zNear) > d0 + 0.35/(zFar - zNear)) discard;
      // Eroded person mask: every tap must be hair/skin, so silhouette-edge texels never pick up the background.
      float fg = 1.;
      if (hasMask > .5) {
        vec2 r = vec2(.012 * size.y / size.x, .012);
        for (int k = 0; k < 9; k++) {
          vec2 o = k == 0 ? vec2(0.) : vec2(cos(float(k) * .785), sin(float(k) * .785)) * r;
          float m = floor(texture2D(maskTex, p + o).r * 255. + .5);
          if (m == 0. || m == 4. || m == 5.) fg = 0.;
        }
      }
      float edge = smoothstep(0., .04, min(min(p.x, 1.-p.x), min(p.y, 1.-p.y)));
      float w = pow(facing, 4.) * quality * fg * edge;
      gl_FragColor = vec4(min(texture2D(frameTex, vec2(p.x, 1.-p.y)).rgb * gain, vec3(1.)) * w, w);
    }`,
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
  transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide,
});

/**
 * Per-vertex image position (px x, px y, depth cm) and camera-space normal for one view, on the dense mesh.
 * Geometry projects through the view pose; on top, the base mesh's landmark residual (measured landmark minus
 * projected fused landmark; decaying along the shell) is subdivided onto the dense mesh so eyes/lips register
 * exactly on the photo.
 */
export function projectView(head: HeadMesh, rm: RenderMesh, pos: Float32Array, normals: Float32Array, fused: Float32Array, frame: FaceFrame, focal: number) {
  const P = unproject(frame, focal);
  const T = poseFor(fused, P, faceNormals(head));
  const proj = (p: number[]) => [(focal * p[0]) / p[2] + frame.w / 2, (focal * p[1]) / p[2] + frame.h / 2, p[2]];
  const res = new Float32Array(head.nVerts * 2);
  for (let i = 0; i < head.nVerts; i++) {
    const src = i < N_FACE ? i : head.shellSource[i];
    const k = i < N_FACE ? 1 : 1 - smoothstep(0, 0.3, head.shellT[i]);
    if (k <= 0) continue;
    const ps = proj(applySim(T, fused.subarray(src * 3, src * 3 + 3)));
    res[i * 2] = (frame.lm[src * 3] * frame.w - ps[0]) * k;
    res[i * 2 + 1] = (frame.lm[src * 3 + 1] * frame.h - ps[1]) * k;
  }
  const dense = rm.apply([{ data: res, size: 2, smooth: true }])[0];
  const n = rm.nVerts;
  const img = new Float32Array(n * 3), nc = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const q = proj(applySim(T, pos.subarray(i * 3, i * 3 + 3)));
    img.set([q[0] + dense[i * 2], q[1] + dense[i * 2 + 1], q[2]], i * 3);
    nc.set(mulV(T.R, normals.subarray(i * 3, i * 3 + 3)), i * 3);
  }
  return { img, nc, pose: T };
}

const faceNormals = (head: HeadMesh) => vertexNormals(head.positions, head.index, head.nVerts).subarray(0, N_FACE * 3);

/** Bakes onto the dense render mesh `rm` with (refined) vertex positions `pos`. */
export function bakeTexture(renderer: THREE.WebGLRenderer, head: HeadMesh, rm: RenderMesh, pos: Float32Array, fused: Float32Array, views: BakeView[], focal: number): BakeResult {
  const normals = vertexNormals(pos, rm.index, rm.nVerts);
  weldNormals(pos, normals);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(rm.uvs, 2));
  geo.setIndex(new THREE.BufferAttribute(rm.index, 1));
  const mesh = new THREE.Mesh(geo);
  mesh.frustumCulled = false;
  const scene = new THREE.Scene(); scene.add(mesh);
  const cam = new THREE.Camera();

  // Half-float: blendable on all WebGL2 GPUs (32-bit float blending needs EXT_float_blend).
  const accum = new THREE.WebGLRenderTarget(ATLAS_W, ATLAS_H, { type: THREE.HalfFloatType, depthBuffer: false });
  const prevTarget = renderer.getRenderTarget();
  const prevClear = renderer.getClearColor(new THREE.Color()), prevAlpha = renderer.getClearAlpha();
  const prevAuto = renderer.autoClear;
  renderer.autoClear = false; // accumulation must survive across views; targets are cleared explicitly
  renderer.setRenderTarget(accum); renderer.setClearColor(0x000000, 0); renderer.clear();

  const gains = exposureGains(head, fused, views, focal);
  for (const [vi, v] of views.entries()) {
    const { w, h } = v.frame;
    uvMat.uniforms.gain.value.fromArray(gains[vi]);
    const { img, nc } = projectView(head, rm, pos, normals, fused, v.frame, focal);
    geo.setAttribute('imgPos', new THREE.BufferAttribute(img, 3));
    geo.setAttribute('nCam', new THREE.BufferAttribute(nc, 3));
    let zMin = Infinity, zMax = -Infinity;
    for (let i = 0; i < rm.nVerts; i++) { zMin = Math.min(zMin, img[i * 3 + 2]); zMax = Math.max(zMax, img[i * 3 + 2]); }

    const depthRT = new THREE.WebGLRenderTarget(w >> 1, h >> 1, { type: THREE.FloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    depthMat.uniforms.size.value.set(w, h);
    depthMat.uniforms.zNear.value = zMin - 1; depthMat.uniforms.zFar.value = zMax + 1;
    mesh.material = depthMat;
    renderer.setRenderTarget(depthRT); renderer.setClearColor(0xffffff, 1); renderer.clear();
    renderer.render(scene, cam);

    const frameTex = new THREE.CanvasTexture(v.image);
    frameTex.colorSpace = THREE.NoColorSpace;
    let maskTex: THREE.DataTexture | null = null;
    if (v.mask) {
      maskTex = new THREE.DataTexture(v.mask.mask, v.mask.w, v.mask.h, THREE.RedFormat, THREE.UnsignedByteType);
      maskTex.minFilter = maskTex.magFilter = THREE.NearestFilter; maskTex.needsUpdate = true;
    }
    Object.assign(uvMat.uniforms.size.value, { x: w, y: h });
    uvMat.uniforms.focal.value = focal;
    uvMat.uniforms.zNear.value = zMin - 1; uvMat.uniforms.zFar.value = zMax + 1;
    uvMat.uniforms.quality.value = v.quality;
    uvMat.uniforms.frameTex.value = frameTex;
    uvMat.uniforms.depthTex.value = depthRT.texture;
    uvMat.uniforms.maskTex.value = maskTex;
    uvMat.uniforms.hasMask.value = maskTex ? 1 : 0;
    mesh.material = uvMat;
    renderer.setRenderTarget(accum);
    renderer.render(scene, cam);
    frameTex.dispose(); maskTex?.dispose(); depthRT.dispose();
  }

  // Copy to a 32-bit target for a portable float readback.
  const read = new THREE.WebGLRenderTarget(ATLAS_W, ATLAS_H, { type: THREE.FloatType, depthBuffer: false });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    uniforms: { t: { value: accum.texture } },
    vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }',
    fragmentShader: 'uniform sampler2D t; varying vec2 vUv; void main(){ gl_FragColor = texture2D(t, vUv); }',
  }));
  quad.frustumCulled = false;
  renderer.setRenderTarget(read); renderer.render(quad, cam);
  const buf = new Float32Array(ATLAS_W * ATLAS_H * 4);
  renderer.readRenderTargetPixels(read, 0, 0, ATLAS_W, ATLAS_H, buf);
  renderer.setRenderTarget(prevTarget); renderer.setClearColor(prevClear, prevAlpha); renderer.autoClear = prevAuto;
  accum.dispose(); read.dispose(); geo.dispose(); quad.geometry.dispose(); (quad.material as THREE.Material).dispose();

  // Normalise and record coverage, then fill unobserved texels by pull-push.
  const maxW = buf.reduce((m, x, i) => (i % 4 === 3 ? Math.max(m, x) : m), 0) || 1;
  let observed = 0, total = 0;
  const cov = new Uint8ClampedArray(ATLAS_W * ATLAS_H);
  for (let i = 0; i < ATLAS_W * ATLAS_H; i++) {
    const w = buf[i * 4 + 3];
    if (w > 1e-6) { for (let c = 0; c < 3; c++) buf[i * 4 + c] /= w; }
    // Confidence in [0,1]: saturates once a texel is seen reasonably head-on.
    const conf = Math.min(1, w / (0.015 * maxW));
    buf[i * 4 + 3] = conf;
    cov[i] = conf * 255;
    total++; if (conf > 0.05) observed++;
  }
  fillHalves(buf);
  capHairHighlights(buf);
  const toCanvas = (fill: (o: Uint8ClampedArray, i: number, j: number) => void) => {
    const cv = document.createElement('canvas'); cv.width = ATLAS_W; cv.height = ATLAS_H;
    const ctx = cv.getContext('2d')!; const id = ctx.createImageData(ATLAS_W, ATLAS_H);
    // GL rows are bottom-up; canvas rows top-down.
    for (let y = 0; y < ATLAS_H; y++) for (let x = 0; x < ATLAS_W; x++) fill(id.data, ((ATLAS_H - 1 - y) * ATLAS_W + x) * 4, y * ATLAS_W + x);
    ctx.putImageData(id, 0, 0);
    return cv;
  };
  const canvas = toCanvas((o, k, i) => { o[k] = buf[i * 4] * 255; o[k + 1] = buf[i * 4 + 1] * 255; o[k + 2] = buf[i * 4 + 2] * 255; o[k + 3] = 255; });
  const coverage = toCanvas((o, k, i) => { o[k] = o[k + 1] = o[k + 2] = cov[i]; o[k + 3] = 255; });
  return { canvas, coverage, observedFraction: observed / total };
}

/**
 * Overhead lights leave a grey-white glare on the top of the hair, which the bake freezes into the texture (it
 * then glows from every angle). Hair texels are colour-neutral (skin is always warm: r - b > ~0.05), so cap
 * neutral texels on the head shell at a little above the median hair brightness. Colour is kept, only scaled.
 */
function capHairHighlights(buf: Float32Array) {
  const lum = (i: number) => 0.3 * buf[i] + 0.59 * buf[i + 1] + 0.11 * buf[i + 2];
  const neutral = (i: number) => buf[i] - buf[i + 2] < 0.025;
  const ls: number[] = [];
  for (let y = 0; y < ATLAS_H; y += 4) for (let x = ATLAS_W / 2; x < ATLAS_W; x += 4) {
    const i = (y * ATLAS_W + x) * 4; if (neutral(i)) ls.push(lum(i));
  }
  if (ls.length < 1000) return; // little hair (bald / covered): nothing to do
  ls.sort((a, b) => a - b);
  const cap = Math.max(0.12, ls[ls.length >> 1] * 1.6);
  for (let y = 0; y < ATLAS_H; y++) for (let x = ATLAS_W / 2; x < ATLAS_W; x++) {
    const i = (y * ATLAS_W + x) * 4; if (!neutral(i)) continue;
    const l = lum(i); if (l <= cap) continue;
    // Soft knee: blend from untouched (just warm) to fully capped (neutral).
    const k = Math.min(1, (0.025 - (buf[i] - buf[i + 2])) / 0.02);
    const f = 1 - k + k * (cap / l);
    buf[i] *= f; buf[i + 1] *= f; buf[i + 2] *= f;
  }
}

/**
 * Hole filling per atlas half: filling the whole atlas at once bled forehead skin from the face half across
 * u = 0.5 into the scalp (a pale stripe over the top of the head). The scalp half is a cylinder (u = 0.5 and
 * u = 1 are the same seam), so it is filled with wrap-around padding.
 */
function fillHalves(buf: Float32Array) {
  const half = ATLAS_W / 2, pad = 256, W = half + 2 * pad;
  const face = new Float32Array(half * ATLAS_H * 4), shell = new Float32Array(W * ATLAS_H * 4);
  for (let y = 0; y < ATLAS_H; y++) {
    face.set(buf.subarray(y * ATLAS_W * 4, (y * ATLAS_W + half) * 4), y * half * 4);
    for (let x = 0; x < W; x++) {
      const sx = half + ((x - pad + half) % half);
      shell.set(buf.subarray((y * ATLAS_W + sx) * 4, (y * ATLAS_W + sx + 1) * 4), (y * W + x) * 4);
    }
  }
  pullPush(face, half, ATLAS_H); pullPush(shell, W, ATLAS_H);
  // Every scalp column meets at the back pole (v -> 0): blend rows near it toward their mean, else the
  // column-to-column differences of the fill show as a dark swirl there.
  for (let y = 0; y < ATLAS_H * 0.2; y++) {
    const k = 1 - y / (ATLAS_H * 0.2), wgt = k * k * (3 - 2 * k), m = [0, 0, 0];
    for (let x = pad; x < pad + half; x++) for (let c = 0; c < 3; c++) m[c] += shell[(y * W + x) * 4 + c] / half;
    for (let x = 0; x < W; x++) for (let c = 0; c < 3; c++) { const i = (y * W + x) * 4 + c; shell[i] = shell[i] * (1 - wgt) + m[c] * wgt; }
  }
  for (let y = 0; y < ATLAS_H; y++) {
    buf.set(face.subarray(y * half * 4, (y + 1) * half * 4), y * ATLAS_W * 4);
    buf.set(shell.subarray((y * W + pad) * 4, (y * W + pad + half) * 4), (y * ATLAS_W + half) * 4);
    // Gutter: the face half's last columns (outside the face oval, unused) continue the scalp across the seam, so
    // bilinear/mipmap sampling at u = 0.5 never picks up face colours (a thin line over the head).
    buf.set(shell.subarray((y * W + pad - 32) * 4, (y * W + pad) * 4), (y * ATLAS_W + half - 32) * 4);
  }
}

/** In-place hole filling: texels with confidence < 1 borrow colour from coarser averaged levels. */
export function pullPush(buf: Float32Array, w: number, h: number) {
  if (w <= 1 || h <= 1) return;
  const cw = Math.ceil(w / 2), ch = Math.ceil(h / 2);
  const coarse = new Float32Array(cw * ch * 4);
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    let r = 0, g = 0, b = 0, a = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const sx = Math.min(w - 1, x * 2 + dx), sy = Math.min(h - 1, y * 2 + dy), i = (sy * w + sx) * 4;
      const wa = buf[i + 3]; r += buf[i] * wa; g += buf[i + 1] * wa; b += buf[i + 2] * wa; a += wa;
    }
    const o = (y * cw + x) * 4;
    if (a > 0) { coarse[o] = r / a; coarse[o + 1] = g / a; coarse[o + 2] = b / a; }
    coarse[o + 3] = Math.min(1, a);
  }
  pullPush(coarse, cw, ch);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4, a = buf[i + 3];
    if (a >= 1) continue;
    // Bilinear sample of the coarser level (nearest would leave visible blocks).
    const fx = Math.min(cw - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), fy = Math.min(ch - 1, Math.max(0, (y + 0.5) / 2 - 0.5));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(cw - 1, x0 + 1), y1 = Math.min(ch - 1, y0 + 1);
    const tx = fx - x0, ty = fy - y0;
    for (let c = 0; c < 3; c++) {
      const v = (coarse[(y0 * cw + x0) * 4 + c] * (1 - tx) + coarse[(y0 * cw + x1) * 4 + c] * tx) * (1 - ty)
        + (coarse[(y1 * cw + x0) * 4 + c] * (1 - tx) + coarse[(y1 * cw + x1) * 4 + c] * tx) * ty;
      buf[i + c] = buf[i + c] * a + v * (1 - a);
    }
    buf[i + 3] = 1;
  }
}

/**
 * Per-view RGB gain that matches each photo's exposure/white balance to the most frontal one, measured on
 * face landmarks both views see head-on (diffuse skin colour does not depend on view direction, so remaining
 * differences are camera auto-exposure/white-balance changes).
 */
export function exposureGains(head: HeadMesh, fused: Float32Array, views: BakeView[], focal: number): number[][] {
  const fn = faceNormals(head);
  const ref = views.reduce((a, b, i) => (Math.hypot(b.frame.yaw, b.frame.pitch) < Math.hypot(views[a].frame.yaw, views[a].frame.pitch) ? i : a), 0);
  const stats = views.map(v => {
    const T = poseFor(fused, unproject(v.frame, focal), fn);
    const ctx = v.image.getContext('2d', { willReadFrequently: true })!;
    const img = ctx.getImageData(0, 0, v.image.width, v.image.height).data;
    const col: (number[] | null)[] = [];
    for (let i = 0; i < N_FACE; i++) {
      const nc = mulV(T.R, fn.subarray(i * 3, i * 3 + 3));
      const p = applySim(T, fused.subarray(i * 3, i * 3 + 3)), l = Math.hypot(p[0], p[1], p[2]);
      const facing = -(nc[0] * p[0] + nc[1] * p[1] + nc[2] * p[2]) / l;
      if (facing < 0.55) { col.push(null); continue; }
      const x = Math.round(v.frame.lm[i * 3] * v.frame.w), y = Math.round(v.frame.lm[i * 3 + 1] * v.frame.h);
      const c = [0, 0, 0];
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const k = ((Math.min(v.frame.h - 1, Math.max(0, y + dy))) * v.image.width + Math.min(v.frame.w - 1, Math.max(0, x + dx))) * 4;
        c[0] += img[k] / 9; c[1] += img[k + 1] / 9; c[2] += img[k + 2] / 9;
      }
      col.push(c);
    }
    return col;
  });
  return views.map((_, k) => [0, 1, 2].map(ch => {
    const r: number[] = [];
    for (let i = 0; i < N_FACE; i++) { const a = stats[ref][i], b = stats[k][i]; if (a && b && b[ch] > 20 && a[ch] > 20) r.push(a[ch] / b[ch]); }
    if (r.length < 20) return 1;
    r.sort((x, y) => x - y);
    return Math.max(0.6, Math.min(1.6, r[r.length >> 1]));
  }));
}
