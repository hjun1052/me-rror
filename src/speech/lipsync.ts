// Per-frame mouth state from the active speech chunk, sampled on the heard audio clock.
import type { MouthState, Viseme, VisemeKey } from '../types.ts';
import { getAnalyser, playbackPosition } from './tts.ts';

// Visemes are sampled this far ahead of the heard audio: the smoothing below and in the animator delays the
// visible mouth by ~0.1 s, so this lands the mouth on the sound (scripts/eval-lipsync.mjs: lag ~0 ms).
const ANTICIPATE = 0.14;
const LOUD_LEAD = 0.04;       // s: loudness skips the per-viseme smoothing, so it needs less lead
const TAU_ATTACK = 0.05;     // s: smoothing time constants
const TAU_RELEASE = 0.1;
const OPENNESS: Partial<Record<Viseme, number>> = { aa: 1, O: 0.8, E: 0.7, U: 0.5, I: 0.5, RR: 0.4, kk: 0.4, nn: 0.3, DD: 0.3, SS: 0.25, CH: 0.35, TH: 0.3, FF: 0.2 };

const smoothed: Partial<Record<Viseme, number>> = {};
let level = 0;
let lastT = 0;
let buf: Float32Array<ArrayBuffer> | null = null;

/** Raw coarticulated targets at timeline time t: trapezoids with ramps overlapping neighbours. */
export function sampleTimeline(keys: VisemeKey[], t: number): Partial<Record<Viseme, number>> {
  const out: Partial<Record<Viseme, number>> = {};
  for (const k of keys) {
    const r = Math.min(0.07, Math.max(0.03, k.dur * 0.6));
    if (t < k.time - r || t > k.time + k.dur + r) continue;
    let e = t < k.time ? (t - (k.time - r)) / r : t > k.time + k.dur ? (k.time + k.dur + r - t) / r : 1;
    e = e * e * (3 - 2 * e); // smoothstep
    const w = e * k.weight;
    if (w > (out[k.viseme] ?? 0)) out[k.viseme] = w;
  }
  // keep total activation <= 1 so blends don't over-open; closures (PP) dominate vowels
  const pp = out.PP ?? 0;
  if (pp > 0) for (const v in out) if (v !== 'PP') out[v as Viseme]! *= 1 - 0.8 * pp;
  const sum = Object.values(out).reduce((s, x) => s + x, 0);
  if (sum > 1) for (const v in out) out[v as Viseme]! /= sum;
  return out;
}

/** Call once per animation frame. */
export function getMouthState(): MouthState {
  const now = performance.now() / 1000;
  const dt = lastT ? Math.min(0.1, now - lastT) : 1 / 60;
  lastT = now;

  const pos = playbackPosition();
  const target = pos ? sampleTimeline(pos.p.timeline, pos.t + ANTICIPATE) : {};
  const speaking = !!pos && pos.t > -0.05 && pos.t < pos.p.duration;

  for (const v of new Set([...Object.keys(smoothed), ...Object.keys(target)]) as Set<Viseme>) {
    const cur = smoothed[v] ?? 0, tgt = target[v] ?? 0;
    const a = 1 - Math.exp(-dt / (tgt > cur ? (v === 'PP' ? 0.015 : TAU_ATTACK) : TAU_RELEASE)); // closures land fast
    const next = cur + (tgt - cur) * a;
    if (next < 0.002 && tgt === 0) delete smoothed[v];
    else smoothed[v] = next;
  }

  // loudness: analyser RMS for real audio, synthetic openness for browser speech
  let lvl = 0, direct = false;
  const an = getAnalyser();
  if (speaking && pos!.p.loud) {
    // precomputed loudness on the same clock (the live analyser lags behind what is heard)
    const L = pos!.p.loud, i = Math.round((pos!.t + LOUD_LEAD) / 0.01);
    lvl = i >= 0 && i < L.length ? L[i] : 0; direct = true;
  } else if (speaking && pos!.p.buffer && an) {
    if (!buf || buf.length !== an.fftSize) buf = new Float32Array(an.fftSize);
    an.getFloatTimeDomainData(buf);
    let s = 0;
    for (const x of buf) s += x * x;
    const db = 10 * Math.log10(s / buf.length + 1e-12);
    lvl = Math.min(1, Math.max(0, (db + 50) / 40)); // -50 dB..-10 dB -> 0..1
  } else if (speaking) {
    for (const v in smoothed) lvl = Math.max(lvl, (OPENNESS[v as Viseme] ?? 0) * smoothed[v as Viseme]!);
  }
  if (direct) level = lvl; // already smoothed (centred, no lag)
  else level += (lvl - level) * (1 - Math.exp(-dt / (lvl > level ? 0.03 : 0.1)));

  return { speaking, level: level < 0.002 ? 0 : level, visemes: { ...smoothed } };
}
