// Collects face observations over many head angles and scores frame quality.
import type { FaceFrame } from '../face/tracker';
import { STABLE } from '../face/canonical';

export interface AngleBin { yaw: number; pitch: number; label: string; required: boolean }
export const BINS: AngleBin[] = [
  { yaw: 0, pitch: 0, label: '정면', required: true },
  { yaw: 15, pitch: 0, label: '왼쪽 15°', required: true },
  { yaw: 30, pitch: 0, label: '왼쪽 30°', required: true },
  { yaw: 45, pitch: 0, label: '왼쪽 45°', required: true },
  { yaw: 60, pitch: 0, label: '왼쪽 옆얼굴', required: false },
  { yaw: -15, pitch: 0, label: '오른쪽 15°', required: true },
  { yaw: -30, pitch: 0, label: '오른쪽 30°', required: true },
  { yaw: -45, pitch: 0, label: '오른쪽 45°', required: true },
  { yaw: -60, pitch: 0, label: '오른쪽 옆얼굴', required: false },
  { yaw: 0, pitch: 15, label: '위', required: true },
  { yaw: 20, pitch: 14, label: '왼쪽 위', required: true },
  { yaw: -20, pitch: 14, label: '오른쪽 위', required: true },
  { yaw: 40, pitch: 13, label: '왼쪽 위 멀리', required: false },
  { yaw: -40, pitch: 13, label: '오른쪽 위 멀리', required: false },
  { yaw: 0, pitch: 25, label: '많이 위 (정수리)', required: false },
  { yaw: 0, pitch: -13, label: '아래', required: true },
  { yaw: 20, pitch: -12, label: '왼쪽 아래', required: true },
  { yaw: -20, pitch: -12, label: '오른쪽 아래', required: true },
  { yaw: 40, pitch: -11, label: '왼쪽 아래 멀리', required: false },
  { yaw: -40, pitch: -11, label: '오른쪽 아래 멀리', required: false },
  { yaw: 0, pitch: -22, label: '많이 아래 (턱 밑)', required: false },
];
const BIN_RADIUS = 7; // degrees
const FRAMES_PER_BIN = 8; // geometry observations per bin
const FILL_TARGET = 4; // "good frames" needed to call a bin complete

export interface Observation { frame: FaceFrame; quality: number; bin: number }
export interface KeyFrame extends Observation { image: HTMLCanvasElement }
export interface QualityReport {
  quality: number;
  issues: string[];
  sharpness: number; brightness: number; motion: number; faceSize: number;
}

export class Scanner {
  obs: Observation[][] = BINS.map(() => []);
  keyframes: (KeyFrame | null)[] = BINS.map(() => null);
  private prev: FaceFrame | null = null;
  private sharpRef = 0;
  private crop = document.createElement('canvas');
  private cctx = this.crop.getContext('2d', { willReadFrequently: true })!;
  /** checkEyes=false for subjects whose eyes read as closed (e.g. the synthetic test head). */
  private checkEyes: boolean;
  /** Relaxed gating for pre-recorded test clips (no user to guide closer / steadier). */
  relaxed = false;
  constructor(checkEyes = true) { this.checkEyes = checkEyes; this.crop.width = this.crop.height = 96; }

  /** Score a frame: sharpness (Laplacian variance), exposure, motion, face size, neutral expression. */
  assess(f: FaceFrame, img: HTMLCanvasElement): QualityReport {
    const { lm, w, h } = f;
    let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
    for (let i = 0; i < 468; i++) { x0 = Math.min(x0, lm[i * 3]); x1 = Math.max(x1, lm[i * 3]); y0 = Math.min(y0, lm[i * 3 + 1]); y1 = Math.max(y1, lm[i * 3 + 1]); }
    const faceSize = (x1 - x0) * w / Math.min(w, h);
    // Inner face crop for sharpness/brightness.
    const cx = (x0 + x1) / 2 * w, cy = (y0 + y1) / 2 * h, s = (x1 - x0) * w * 0.6;
    this.cctx.drawImage(img, cx - s / 2, cy - s / 2, s, s, 0, 0, 96, 96);
    const px = this.cctx.getImageData(0, 0, 96, 96).data;
    const g = new Float32Array(96 * 96);
    let mean = 0;
    for (let i = 0; i < g.length; i++) { g[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2]; mean += g[i]; }
    mean /= g.length;
    let lap = 0, n = 0;
    for (let y = 1; y < 95; y++) for (let x = 1; x < 95; x++) {
      const i = y * 96 + x;
      const l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - 96] - g[i + 96];
      lap += l * l; n++;
    }
    const sharpness = lap / n;
    this.sharpRef = Math.max(this.sharpRef * 0.995, sharpness);
    let motion = 0;
    if (this.prev) {
      for (const i of STABLE) motion += Math.hypot((lm[i * 3] - this.prev.lm[i * 3]) * w, (lm[i * 3 + 1] - this.prev.lm[i * 3 + 1]) * h);
      // px per second per 100 px of face width (frame-rate independent)
      motion /= (STABLE.length * Math.max(1, (x1 - x0) * w) / 100) * Math.max(0.016, (f.time - this.prev.time) / 1000);
    }
    this.prev = f;

    const issues: string[] = [];
    let q = 1;
    const sharpRel = sharpness / (this.sharpRef || 1);
    q *= Math.min(1, 0.25 + sharpRel);
    if (mean < 60) { issues.push('조명이 어둡습니다'); q *= mean / 60; }
    if (mean > 215) { issues.push('너무 밝습니다'); q *= 0.6; }
    if (motion > 60) { issues.push('조금 더 천천히 움직여 주세요'); q *= Math.max(0.15, 60 / motion); }
    if (faceSize < 0.28 && !this.relaxed) { issues.push('카메라에 조금 더 가까이 와 주세요'); q *= faceSize / 0.28; }
    if (faceSize > 0.85) { issues.push('조금 뒤로 물러나 주세요'); q *= 0.5; }
    if (x0 < 0.02 || x1 > 0.98 || y0 < 0.02 || y1 > 0.98) { issues.push('얼굴이 화면 밖으로 나갔습니다'); q *= 0.2; }
    const b = f.blend;
    if (this.checkEyes && ((b.eyeBlinkLeft ?? 0) > 0.45 || (b.eyeBlinkRight ?? 0) > 0.45)) { issues.push('눈을 떠 주세요'); q *= 0.3; }
    if ((b.jawOpen ?? 0) > 0.2 || (b.mouthSmileLeft ?? 0) + (b.mouthSmileRight ?? 0) > 0.7) { issues.push('무표정을 유지해 주세요'); q *= 0.3; }
    return { quality: q, issues, sharpness, brightness: mean, motion, faceSize };
  }

  nearestBin(yaw: number, pitch: number) {
    let best = -1, bd = BIN_RADIUS;
    BINS.forEach((b, i) => { const d = Math.hypot(b.yaw - yaw, b.pitch - pitch); if (d < bd) { bd = d; best = i; } });
    return best;
  }

  /** Feed one tracked frame + the exact image it was detected on. Returns the quality report. */
  add(f: FaceFrame, img: HTMLCanvasElement): QualityReport {
    const rep = this.assess(f, img);
    const bin = this.nearestBin(f.yaw, f.pitch);
    if (bin < 0 || rep.quality < 0.35) return rep;
    const list = this.obs[bin];
    // Keep diverse observations: skip frames too close in time to the last kept one.
    const last = list[list.length - 1];
    if (!last || f.time - last.frame.time > 120) {
      list.push({ frame: f, quality: rep.quality, bin });
      if (list.length > FRAMES_PER_BIN) { list.sort((a, b) => b.quality - a.quality); list.length = FRAMES_PER_BIN; }
    }
    // Keyframe for texturing: best quality, closest to the bin centre.
    const centered = rep.quality * (1 - 0.5 * Math.hypot(BINS[bin].yaw - f.yaw, BINS[bin].pitch - f.pitch) / BIN_RADIUS);
    const kf = this.keyframes[bin];
    if (!kf || centered > kf.quality) {
      const image = kf?.image ?? document.createElement('canvas');
      image.width = f.w; image.height = f.h;
      image.getContext('2d')!.drawImage(img, 0, 0, f.w, f.h);
      this.keyframes[bin] = { frame: f, quality: centered, bin, image };
    }
    return rep;
  }

  progress(bin: number) {
    return Math.min(1, this.obs[bin].filter(o => o.quality > 0.5).length / FILL_TARGET);
  }
  get complete() { return BINS.every((b, i) => !b.required || this.progress(i) >= 1); }
  get totalProgress() { return BINS.reduce((s, _, i) => s + this.progress(i) * (BINS[i].required ? 1 : 0.5), 0) / BINS.reduce((s, b) => s + (b.required ? 1 : 0.5), 0); }
  /** Next bin the user should aim for (required first). */
  nextTarget(): number {
    const order = BINS.map((_, i) => i).filter(i => this.progress(i) < 1);
    return order.find(i => BINS[i].required) ?? order[0] ?? -1;
  }
}
