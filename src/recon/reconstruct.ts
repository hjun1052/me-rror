// Reconstruction pipeline: multi-view geometry fusion -> head shell -> silhouette carving ->
// multi-view texture bake -> eye/skin colour sampling.
import * as THREE from 'three';
import { EYE_L, EYE_R, N_FACE } from '../face/canonical';
import { createSegmenter } from '../face/tracker';
import { fuseAuto, frameError, unproject, poseFor } from './fuse';
import { buildHead, closeRestLips, SHELL_RINGS, type HeadMesh } from './head';
import { applySim, vertexNormals } from './math';
import type { KeyFrame, Observation } from './scanner';
import { bakeTexture, exposureGains, type BakeView } from './texture';
import { fitEars, maskOutEars, type EarData } from './ears';
import { buildRenderMesh } from './renderMesh';
import { refineWithDepth } from './depthRefine';
import { refinePhotometric } from './photoRefine';
import { extractIrisTexture } from '../avatar/eyes';
import { computeExpressions, type ExpressionCapture } from './expressions';
import type { FaceFrame } from '../face/tracker';

export interface AvatarData {
  version: 1;
  createdAt: number;
  verts: Float32Array; // fused landmarks 478*3 (head frame, cm)
  headPositions: Float32Array; // final head mesh positions (after silhouette carving)
  texture: HTMLCanvasElement | Blob;
  coverage: HTMLCanvasElement | Blob;
  irisColor: [number, number, number];
  scleraColor: [number, number, number];
  skinColor: [number, number, number];
  clothesColor?: [number, number, number] | null;
  /** Neck width (cm, head frame) measured on the frontal photo; absent = generic neck. */
  neckWidth?: number | null;
  ears?: EarData[];
  stats: { frames: number; keyframes: number; hfov?: number; droppedFrames?: number; errFused: number; errSingle: number; observedFraction: number; carvedVerts: number };
  /** Dense-mesh displacement from depth refinement (render mesh vertex order, see renderMesh.ts). */
  detail?: Float32Array;
  /** Iris textures unwrapped from the most frontal photo (null if the eye was too closed). */
  irisL?: HTMLCanvasElement | Blob | null; irisR?: HTMLCanvasElement | Blob | null;
  refine?: Record<string, unknown> | null;
  /** Optional personal expression deltas captured from the user (face verts only, 468*3). */
  expressions?: Record<string, Float32Array>;
}

const tick = () => new Promise(r => setTimeout(r, 0));

export async function reconstruct(
  observations: Observation[], keyframes: KeyFrame[], hfov: number, renderer: THREE.WebGLRenderer,
  onStage: (label: string, p: number) => void,
  extras: { neutral: FaceFrame[]; captures: ExpressionCapture[] } = { neutral: [], captures: [] },
): Promise<AvatarData> {
  onStage('다중 시점 형상 융합', 0.05); await tick();
  const fusedRaw = fuseAuto(observations.map(o => ({ frame: o.frame, quality: o.quality })), hfov);
  hfov = fusedRaw.hfov; // self-calibrated camera field of view
  const fused = { ...fusedRaw, verts: closeRestLips(fusedRaw.verts) };
  onStage('머리 형상 생성', 0.3); await tick();
  const head = buildHead(fused.verts);

  // Texture keyframes that disagree with the fused shape (misdetections, blur) would smear wrong pixels.
  const kfErr = keyframes.map(k => frameError(fused.verts, k.frame, fused.focal));
  const medErr = [...kfErr].sort((a, b) => a - b)[kfErr.length >> 1] ?? 0;
  keyframes = keyframes.filter((_, i) => kfErr[i] <= Math.max(3.5, 2.5 * medErr));
  onStage('인물 영역 분할', 0.38); await tick();
  const seg = await createSegmenter();
  const views: BakeView[] = keyframes.map(k => ({ frame: k.frame, quality: k.quality, image: k.image, mask: seg.segment(k.image) }));
  seg.close();

  onStage('실루엣 기반 머리 윤곽 보정', 0.5); await tick();
  const carvedVerts = carveShell(head, fused.verts, views, fused.focal);

  onStage('깊이 기반 정밀 형상 복원 (모델 로딩)', 0.55); await tick();
  const rm = buildRenderMesh(head);
  const faceN = vertexNormals(head.positions, head.index, head.nVerts).subarray(0, N_FACE * 3);
  let detail: Float32Array = new Float32Array(rm.nVerts * 3);
  let refine: Record<string, unknown> | null = null;
  // Refinement strategy (A/B switch for evaluation): photometric MVS on the face + monocular-depth fusion on the skull.
  const mode = new URLSearchParams(location.search).get('refine') ?? 'photo'; // depth-on-skull measured worse vs ground truth (6.2 -> 7.5 mm), kept opt-in
  const dviews = views.map(v => ({ ...v, pose: poseFor(fused.verts, unproject(v.frame, fused.focal), faceN) }));
  if (mode.includes('depth')) {
    try {
      const shellOnly = mode.includes('depthshell');
      const r = await refineWithDepth(rm, dviews, fused.focal, i => onStage(`깊이 기반 머리 형상 복원 (${i + 1}/${views.length})`, 0.55 + 0.15 * (i + 1) / views.length), shellOnly ? (i => rm.uvs[i * 2] >= 0.5) : undefined);
      detail = r.disp; refine = { depth: r.stats };
    } catch (e) { console.warn('depth refinement skipped', e); }
  }
  if (mode.includes('photo')) {
    onStage('다중 시점 광학 정합으로 얼굴 정밀화', 0.72); await tick();
    const basePos = rm.positions.map((v, i) => v + detail[i]);
    const r = refinePhotometric(rm, basePos, dviews, fused.focal, i => rm.uvs[i * 2] < 0.5);
    for (let i = 0; i < detail.length; i++) detail[i] += r.disp[i];
    refine = { ...refine, photo: r.stats };
  }
  const pos = rm.positions.map((v, i) => v + detail[i]);

  // Ears first, so the bake can leave the photographed ears off the skull texture.
  onStage('귀 위치·크기 맞춤', 0.8); await tick();
  let ears: EarData[] = [];
  try { ears = fitEars(head, fused.verts, views, dviews.map(v => v.pose), fused.focal, exposureGains(head, fused.verts, views, fused.focal), pos); }
  catch (e) { console.warn('ear fit skipped', e); }

  onStage('다중 시점 텍스처 베이킹', 0.84); await tick();
  const bake = bakeTexture(renderer, head, rm, pos, fused.verts, maskOutEars(views, dviews.map(v => v.pose), ears, fused.focal), fused.focal);

  onStage('눈·피부 색 추출', 0.9); await tick();
  const front = views.reduce((a, b) => (Math.hypot(b.frame.yaw, b.frame.pitch) < Math.hypot(a.frame.yaw, a.frame.pitch) ? b : a));
  const { iris, sclera } = sampleEyeColors(front);
  const irisL = extractIrisTexture(front.image, front.frame.lm, front.frame.w, front.frame.h, 'L');
  const irisR = extractIrisTexture(front.image, front.frame.lm, front.frame.w, front.frame.h, 'R');
  const skinColor = sampleAtlas(bake.canvas, head, [50, 280, 101, 330, 151]);
  const clothesColor = sampleMaskColor(front, 4);
  const neckWidth = measureNeckWidth(front, fused.verts);
  let expressions: Record<string, Float32Array> = {};
  try { expressions = computeExpressions(extras.neutral, extras.captures, hfov); }
  catch (e) { console.warn('expression capture skipped', e); } // procedural shapes remain
  onStage('완료', 1);
  return {
    version: 1, createdAt: Date.now(), verts: fused.verts, headPositions: head.positions,
    texture: bake.canvas, coverage: bake.coverage, irisColor: iris, scleraColor: sclera, skinColor,
    stats: { frames: observations.length, keyframes: keyframes.length, hfov: +hfov.toFixed(1), droppedFrames: fusedRaw.dropped, errFused: fused.errFused, errSingle: fused.errSingle, observedFraction: bake.observedFraction, carvedVerts },
    expressions, detail, refine, irisL, irisR, clothesColor, neckWidth, ears,
  };
}

/**
 * Visual-hull refinement of the inferred skull: shrink/grow each shell vertex along its ray from the
 * head centre to the largest radius whose projection stays on the head (hair/skin, not background) in every
 * keyframe, so hair volume becomes geometry. Rays never constrained (e.g. the back of the head) keep the anatomical prior.
 */
function carveShell(head: HeadMesh, fused: Float32Array, views: BakeView[], focal: number): number {
  const faceNormals = vertexNormals(head.positions, head.index, head.nVerts).subarray(0, N_FACE * 3);
  const poses = views.map(v => poseFor(fused, unproject(v.frame, focal), faceNormals));
  const c = head.center;
  const ring = (head.nVerts - N_FACE - 1) / (SHELL_RINGS - 1);
  const ratio = new Float32Array(head.nVerts).fill(1);
  let changed = 0;
  // Below ear level, long hair hangs beside the jaw: only skin counts as head there, otherwise the skull
  // would stay as wide as the hair and the face reads bloated. Above, hair is part of the head volume.
  const earY = (fused[234 * 3 + 1] + fused[454 * 3 + 1]) / 2, earZ = (fused[234 * 3 + 2] + fused[454 * 3 + 2]) / 2;
  // 1 = head pixel, 0 = background, -1 = outside the image (no evidence).
  const isFg = (v: BakeView, x: number, y: number, low: boolean) => {
    const m = v.mask!; const mx = Math.round((x / v.frame.w) * m.w), my = Math.round((y / v.frame.h) * m.h);
    if (mx < 0 || my < 0 || mx >= m.w || my >= m.h) return -1;
    for (const [dx, dy] of [[0, 0], [3, 0], [-3, 0], [0, 3], [0, -3]]) {
      const xx = Math.min(m.w - 1, Math.max(0, mx + dx)), yy = Math.min(m.h - 1, Math.max(0, my + dy));
      const c = m.mask[yy * m.w + xx];
      if (low ? c === 2 || c === 3 : c === 1 || c === 2 || c === 3 || c === 5) return 1; // not clothes (collars)
    }
    return 0;
  };
  for (let i = N_FACE; i < head.nVerts; i++) {
    const t = head.shellT[i];
    if (t < 0.04) continue;
    const p = head.positions.subarray(i * 3, i * 3 + 3);
    const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    // Search outward far enough to reach the hair silhouette (hair adds 1-4 cm over the skull). A point is carved
    // when >=2 views see background there (a single bad mask or pose can't cut the hair). Views where the point
    // projects onto the head prove nothing (it may just be hidden behind it), so they don't vote for keeping it.
    // Radii that fall outside every frame (e.g. above the crown when the head touches the top of the picture)
    // carry no evidence and are skipped instead of counting as "head". A point seen in only one frame is carved
    // if that frame sees background there.
    const R_MAX = 1.6;
    let best = -1, sawOutside = false;
    for (let r = R_MAX; r >= 0.8; r -= 0.02) {
      const q = [c[0] + d[0] * r, c[1] + d[1] * r, c[2] + d[2] * r];
      let bg = 0, seen = 0;
      // Hair hanging beside the jaw is not head; behind the ears (nape) it is.
      const low = q[1] < earY - 1 && q[2] > earZ;
      for (const [k, v] of views.entries()) {
        const pc = applySim(poses[k], q);
        const f = isFg(v, (focal * pc[0]) / pc[2] + v.frame.w / 2, (focal * pc[1]) / pc[2] + v.frame.h / 2, low);
        if (f !== -1) seen++;
        if (f === 0) bg++;
      }
      if (seen === 0) continue;
      if (bg >= Math.min(2, seen)) { sawOutside = true; continue; }
      best = r; break;
    }
    // Inside already at the first radius with evidence: no view bounds this ray (e.g. the back of the head), keep the prior.
    ratio[i] = !sawOutside ? 1 : best < 0 ? 0.8 : Math.min(best, 1.45);
  }
  // Smooth ratios over the shell grid, then blend in gradually away from the face.
  for (let it = 0; it < 4; it++) {
    const next = ratio.slice();
    for (let i = N_FACE; i < head.nVerts - 1; i++) {
      const k = Math.floor((i - N_FACE) / ring), j = (i - N_FACE) % ring;
      const nb: number[] = [];
      const at = (kk: number, jj: number) => N_FACE + kk * ring + ((jj + ring - 1) % (ring - 1));
      if (k > 0) nb.push(at(k - 1, j)); if (k < SHELL_RINGS - 2) nb.push(at(k + 1, j));
      nb.push(at(k, j - 1), at(k, j + 1));
      next[i] = 0.5 * ratio[i] + 0.5 * nb.reduce((a, n) => a + ratio[n], 0) / nb.length;
    }
    ratio.set(next);
    // Seam duplicates (j = ring-1) must stay welded to j = 0.
    for (let k = 0; k < SHELL_RINGS - 1; k++) ratio[N_FACE + k * ring + ring - 1] = ratio[N_FACE + k * ring];
  }
  // Toward the back pole every ring converges: blend each ring toward its mean so the pole stays smooth.
  for (let k = 0; k < SHELL_RINGS - 1; k++) {
    let m = 0; for (let j = 0; j < ring - 1; j++) m += ratio[N_FACE + k * ring + j]; m /= ring - 1;
    const t = head.shellT[N_FACE + k * ring], w = Math.min(1, Math.max(0, (t - 0.6) / 0.35));
    for (let j = 0; j < ring; j++) { const i = N_FACE + k * ring + j; ratio[i] = ratio[i] * (1 - w) + m * w; }
    if (k === SHELL_RINGS - 2) ratio[head.nVerts - 1] = m;
  }
  for (let i = N_FACE; i < head.nVerts; i++) {
    const k = Math.min(1, head.shellT[i] / 0.2);
    const r = 1 + (ratio[i] - 1) * k * k;
    if (Math.abs(r - 1) > 0.01) changed++;
    for (let a = 0; a < 3; a++) head.positions[i * 3 + a] = c[a] + (head.positions[i * 3 + a] - c[a]) * r;
  }
  return changed;
}

function sampleEyeColors(v: BakeView) {
  const ctx = v.image.getContext('2d', { willReadFrequently: true })!;
  const { lm, w, h } = v.frame;
  const px = (i: number) => [lm[i * 3] * w, lm[i * 3 + 1] * h];
  const iris: number[][] = [], sclera: number[][] = [];
  for (const eye of [EYE_L, EYE_R]) {
    const [cx, cy] = px(eye.iris[0]);
    const r = Math.hypot(px(eye.iris[1])[0] - cx, px(eye.iris[1])[1] - cy);
    const d = ctx.getImageData(Math.round(cx - r), Math.round(cy - r), Math.max(1, Math.round(2 * r)), Math.max(1, Math.round(2 * r))).data;
    for (let i = 0; i < d.length; i += 4) iris.push([d[i], d[i + 1], d[i + 2]]);
    for (const corner of [eye.outer, eye.inner]) {
      const [x, y] = px(corner);
      const sx = x + (cx - x) * 0.45, sy = y + (cy - y) * 0.45;
      const s = ctx.getImageData(Math.round(sx) - 1, Math.round(sy) - 1, 3, 3).data;
      for (let i = 0; i < s.length; i += 4) sclera.push([s[i], s[i + 1], s[i + 2]]);
    }
  }
  // Iris: drop pupil (darkest) and specular glints (brightest), take the middle band.
  const lum = (c: number[]) => c[0] + c[1] + c[2];
  iris.sort((a, b) => lum(a) - lum(b));
  const mid = iris.slice(Math.floor(iris.length * 0.35), Math.floor(iris.length * 0.8));
  const avg = (a: number[][]) => [0, 1, 2].map(k => a.reduce((s, c) => s + c[k], 0) / Math.max(1, a.length)) as [number, number, number];
  sclera.sort((a, b) => lum(b) - lum(a));
  const scl = avg(sclera.slice(0, Math.max(1, Math.floor(sclera.length / 2))));
  // Shaded sclera reads grey in photos; lift it toward a natural white while keeping its tint.
  const lift = 225 / Math.max(1, Math.max(...scl));
  return { iris: avg(mid), sclera: scl.map(x => Math.min(240, x * lift)) as [number, number, number] };
}

function sampleAtlas(cv: HTMLCanvasElement, head: HeadMesh, ids: number[]): [number, number, number] {
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  const acc = [0, 0, 0];
  for (const i of ids) {
    const x = Math.round(head.uvs[i * 2] * cv.width), y = Math.round((1 - head.uvs[i * 2 + 1]) * cv.height);
    const d = ctx.getImageData(x - 2, y - 2, 5, 5).data;
    for (let k = 0; k < d.length; k += 4) { acc[0] += d[k]; acc[1] += d[k + 1]; acc[2] += d[k + 2]; }
  }
  const n = ids.length * 25;
  return [acc[0] / n, acc[1] / n, acc[2] / n];
}

/**
 * Neck width from the frontal photo: skin run (body/face-skin classes) through the chin's x, a little below the
 * chin, scaled to cm by the face width (landmarks 234-454) in the same photo. Median of a few rows.
 */
function measureNeckWidth(v: BakeView, verts: Float32Array): number | null {
  if (!v.mask) return null;
  const { mask, w, h } = v.mask, lm = v.frame.lm;
  const px = (i: number) => [lm[i * 3] * w, lm[i * 3 + 1] * h];
  const [ax, ay] = px(234), [bx, by] = px(454), [cx, cy] = px(152);
  const facePx = Math.hypot(bx - ax, by - ay);
  const faceCm = Math.hypot(verts[454 * 3] - verts[234 * 3], verts[454 * 3 + 1] - verts[234 * 3 + 1], verts[454 * 3 + 2] - verts[234 * 3 + 2]);
  const skin = (x: number, y: number) => { const c = mask[Math.round(y) * w + Math.round(x)]; return c === 2 || c === 3; };
  const widths: number[] = [];
  for (let f = 0.25; f <= 0.45; f += 0.05) {
    const y = cy + f * facePx; if (y >= h - 1) break;
    if (!skin(cx, y)) continue;
    let l = cx, r = cx;
    while (l > 0 && skin(l - 1, y)) l--;
    while (r < w - 1 && skin(r + 1, y)) r++;
    widths.push(r - l + 1);
  }
  if (widths.length < 2) return null;
  widths.sort((a, b) => a - b);
  const cm = (widths[widths.length >> 1] / facePx) * faceCm;
  return Math.min(0.95 * faceCm, Math.max(0.55 * faceCm, cm));
}

/** Average colour of one segmentation class (e.g. 4 = clothes) in a view, or null if barely present. */
function sampleMaskColor(v: BakeView, cls: number): [number, number, number] | null {
  if (!v.mask) return null;
  const d = v.image.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, v.image.width, v.image.height).data;
  const acc = [0, 0, 0]; let n = 0;
  const { mask, w, h } = v.mask;
  for (let y = 0; y < h; y += 2) for (let x = 0; x < w; x += 2) {
    if (mask[y * w + x] !== cls) continue;
    const k = (Math.floor((y / h) * v.image.height) * v.image.width + Math.floor((x / w) * v.image.width)) * 4;
    acc[0] += d[k]; acc[1] += d[k + 1]; acc[2] += d[k + 2]; n++;
  }
  return n > 200 ? [acc[0] / n, acc[1] / n, acc[2] / n] : null;
}
