// Korean text -> timed viseme keys. Pure module (no runtime imports).
import type { Viseme, VisemeKey } from '../types.ts';

/** One articulatory segment. `v === null` is a pause. `len` is in relative units. */
export interface Phone { v: Viseme | null; w: number; len: number; nuc?: boolean }
export interface WordTiming { text: string; start: number; dur: number }
export interface Region { start: number; end: number }

// Relative unit lengths: consonants short, vowel nuclei long.
const ONSET = 0.55, GLIDE = 0.35, NUC = 1.0, CODA_LEN = 0.5, H_EXTRA = 0.3;
const PAUSE_SPACE = 0.15, PAUSE_COMMA = 1.5, PAUSE_STOP = 2.5;
/** Seconds per unit at rate 1 (~6.5 syllables/s). Used only for estimates. */
export const SEC_PER_UNIT = 0.085;

// 19 initials: ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ (ㅇ silent, ㅎ = breathy, takes vowel shape)
const INITIAL: (Viseme | null)[] = ['kk', 'kk', 'nn', 'DD', 'DD', 'RR', 'PP', 'PP', 'PP', 'SS', 'SS', null, 'CH', 'CH', 'CH', 'kk', 'DD', 'PP', null];
const H_INITIAL = 18;
const NG_INITIAL = 11;

// 21 medials as [glide, nucleus] "viseme:weight" pairs. ㅓ is open and unrounded (a lighter aa, not O).
// ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ
const MEDIAL: [string | null, string][] = [
  [null, 'aa:1'], [null, 'E:.9'], ['I:.5', 'aa:1'], ['I:.5', 'E:.9'], [null, 'aa:.7'], [null, 'E:.85'],
  ['I:.5', 'aa:.7'], ['I:.5', 'E:.85'], [null, 'O:1'], ['U:.7', 'aa:1'], ['U:.7', 'E:.9'], ['U:.6', 'E:.85'],
  ['I:.5', 'O:1'], [null, 'U:1'], ['U:.7', 'aa:.7'], ['U:.7', 'E:.85'], ['U:.7', 'I:1'], ['I:.5', 'U:1'],
  [null, 'I:.55'], ['I:.5', 'I:1'], [null, 'I:1'],
];

// 28 finals (0 = none), pronounced as the 7 representative codas.
const CODA: (Viseme | null)[] = [null, 'kk', 'kk', 'kk', 'nn', 'nn', 'nn', 'DD', 'nn', 'kk', 'PP', 'nn', 'nn', 'nn', 'PP', 'nn',
  'PP', 'PP', 'PP', 'DD', 'DD', 'kk', 'DD', 'DD', 'kk', 'DD', 'PP', null];
// Simple codas that move to the next syllable before a silent ㅇ (연음): 먹어 -> 머거.
const LIAISON: Partial<Record<number, Viseme>> = { 1: 'kk', 2: 'kk', 4: 'nn', 7: 'DD', 8: 'RR', 16: 'PP', 17: 'PP', 19: 'SS', 20: 'SS', 22: 'CH', 23: 'CH', 24: 'kk', 25: 'DD', 26: 'PP' };

const LATIN_VOWEL: Record<string, Viseme> = { a: 'aa', e: 'E', i: 'I', o: 'O', u: 'U', y: 'I' };
const LATIN_CONS: Record<string, Viseme> = {
  b: 'PP', m: 'PP', p: 'PP', f: 'FF', v: 'FF', d: 'DD', t: 'DD', n: 'nn', l: 'nn', k: 'kk', g: 'kk', c: 'kk', q: 'kk',
  x: 'kk', s: 'SS', z: 'SS', j: 'CH', r: 'RR', w: 'U', th: 'TH', ch: 'CH', sh: 'CH', ph: 'FF',
};

const DIG = ['영', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구'];

/** Sino-Korean reading of a digit string (e.g. "2024" -> "이천이십사"). */
export function sinoKorean(digits: string): string {
  if (/^0\d/.test(digits) || digits.length > 16) return [...digits].map((d) => DIG[+d]).join('');
  if (/^0+$/.test(digits)) return '영';
  const big = ['', '만', '억', '조'], small = ['', '십', '백', '천'];
  let out = '';
  const groups: string[] = [];
  for (let i = digits.length; i > 0; i -= 4) groups.unshift(digits.slice(Math.max(0, i - 4), i));
  groups.forEach((g, gi) => {
    let s = '';
    const n = g.length;
    for (let i = 0; i < n; i++) {
      const d = +g[i], pos = n - 1 - i;
      if (!d) continue;
      s += (d === 1 && pos > 0 ? '' : DIG[d]) + small[pos];
    }
    if (s) out += (s === '일' && groups.length - 1 - gi === 1 ? '' : s) + big[groups.length - 1 - gi];
  });
  return out;
}

function expandNumbers(text: string): string {
  return text.replace(/\d+(?:\.\d+)?/g, (m) => {
    const [a, b] = m.split('.');
    return sinoKorean(a) + (b ? '점' + [...b].map((d) => DIG[+d]).join('') : '');
  });
}

function vw(s: string): Phone & { v: Viseme } {
  const [v, w] = s.split(':');
  return { v: v as Viseme, w: +w, len: 0 };
}

/** Text -> articulatory segments (leading/trailing pauses trimmed). */
export function textToPhones(text: string): Phone[] {
  const src = expandNumbers(text.normalize('NFC'));
  const out: Phone[] = [];
  const pause = (len: number) => {
    const last = out[out.length - 1];
    if (last && last.v === null) last.len = Math.max(last.len, len);
    else out.push({ v: null, w: 0, len });
  };
  let carry: Viseme | null = null; // liaison consonant for the next syllable
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    const code = ch.charCodeAt(0) - 0xac00;
    if (code >= 0 && code < 11172) {
      const L = Math.floor(code / 588), V = Math.floor((code % 588) / 28), T = code % 28;
      const onset = carry ?? INITIAL[L];
      carry = null;
      if (onset) out.push({ v: onset, w: onset === 'PP' ? 1 : 0.7, len: onset === 'PP' ? 0.6 : ONSET });
      const [g, n] = MEDIAL[V];
      if (g) out.push({ ...vw(g), len: GLIDE });
      out.push({ ...vw(n), len: NUC + (L === H_INITIAL ? H_EXTRA : 0), nuc: true });
      if (T) {
        const next = src.charCodeAt(i + 1) - 0xac00;
        const nextSilent = next >= 0 && next < 11172 && Math.floor(next / 588) === NG_INITIAL;
        if (nextSilent && LIAISON[T]) carry = LIAISON[T]!;
        else if (CODA[T]) out.push({ v: CODA[T], w: CODA[T] === 'PP' ? 1 : 0.6, len: CODA[T] === 'PP' ? 0.6 : CODA_LEN });
      }
      continue;
    }
    carry = null;
    const lc = ch.toLowerCase();
    if (lc >= 'a' && lc <= 'z') {
      const di = (lc + (src[i + 1] ?? '')).toLowerCase();
      if (di.length === 2 && LATIN_CONS[di]) { out.push({ v: LATIN_CONS[di], w: 0.7, len: ONSET }); i++; continue; }
      if (LATIN_VOWEL[lc]) out.push({ v: LATIN_VOWEL[lc], w: 0.8, len: 0.8, nuc: true });
      else if (LATIN_CONS[lc]) out.push({ v: LATIN_CONS[lc], w: LATIN_CONS[lc] === 'PP' ? 1 : 0.6, len: ONSET });
      continue; // 'h' etc: no visible shape
    }
    if (/[.?!…。\n]/.test(ch)) pause(PAUSE_STOP);
    else if (/[,;:·~\-—]/.test(ch)) pause(PAUSE_COMMA);
    else if (/\s/.test(ch)) pause(PAUSE_SPACE);
    // anything else (emoji, symbols, lone jamo) is stripped
  }
  while (out.length && out[0].v === null) out.shift();
  while (out.length && out[out.length - 1].v === null) out.pop();
  return out;
}

/** Total relative length of a text (for proportional timing). */
export function unitsOf(text: string): number {
  return textToPhones(text).reduce((s, p) => s + p.len, 0);
}

/** Rough spoken duration estimate in seconds. */
export function estimateDuration(text: string, rate = 1): number {
  return (unitsOf(text) * SEC_PER_UNIT) / Math.max(0.3, rate);
}

/** Lay phones out uniformly (by units) over [start, start+dur]. */
export function phonesToKeys(phones: Phone[], start: number, dur: number): VisemeKey[] {
  const total = phones.reduce((s, p) => s + p.len, 0);
  if (!total || dur <= 0) return [];
  const k = dur / total;
  const keys: VisemeKey[] = [];
  let t = start;
  for (const p of phones) {
    if (p.v) keys.push({ time: t, dur: p.len * k, viseme: p.v, weight: p.w, ...(p.nuc ? { nuc: true } : {}) });
    t += p.len * k;
  }
  return keys;
}

/** Visemes for `text` spread over `duration` seconds (no timing info available). */
export function textToVisemes(text: string, duration: number, start = 0): VisemeKey[] {
  return phonesToKeys(textToPhones(text), start, duration);
}

/** Distribute each word's syllables inside its known time span (edge-tts word boundaries). */
export function alignToWords(words: WordTiming[]): VisemeKey[] {
  return words.flatMap((w) => phonesToKeys(textToPhones(w.text), w.start, w.dur));
}

/**
 * Map phones onto voiced regions of real audio: concatenate regions into one "voiced time" axis,
 * place speech units proportionally on it (text pauses get no time: silences are the region gaps),
 * then map back to real time. A phone straddling a gap is moved to the region holding most of it.
 */
export function alignToRegions(text: string, regions: Region[]): VisemeKey[] {
  const phones = textToPhones(text).filter((p) => p.v);
  const regs = regions.filter((r) => r.end > r.start);
  const units = phones.reduce((s, p) => s + p.len, 0);
  const voiced = regs.reduce((s, r) => s + r.end - r.start, 0);
  if (!phones.length || !voiced) return [];
  const k = voiced / units;
  // voiced-axis position -> [region index, real time]
  const toReal = (v: number): [number, number] => {
    for (let i = 0; i < regs.length; i++) {
      const len = regs[i].end - regs[i].start;
      if (v <= len + 1e-9 || i === regs.length - 1) return [i, regs[i].start + Math.min(v, len)];
      v -= len;
    }
    return [0, 0];
  };
  const keys: VisemeKey[] = [];
  let u = 0;
  for (const p of phones) {
    const [ra, a] = toReal(u * k);
    const [rb, b] = toReal((u + p.len) * k);
    u += p.len;
    let s = a, e = b;
    if (ra !== rb) {
      const inA = regs[ra].end - a, inB = b - regs[rb].start;
      if (inA >= inB) e = regs[ra].end;
      else s = regs[rb].start;
    }
    if (e > s) keys.push({ time: s, dur: e - s, viseme: p.v!, weight: p.w, ...(p.nuc ? { nuc: true } : {}) });
  }
  return keys;
}

/**
 * Snap syllables to the audio: inside each span (a word or voiced region), move every vowel nucleus to a loudness
 * peak near its proportional position (vowels are the loud part of a syllable; consonants sit in the dips between),
 * keeping order and a minimum spacing, then time-warp all keys piecewise-linearly between those anchors.
 * `env` is loudness 0..1 per `hop` seconds.
 */
export function snapToEnvelope(keys: VisemeKey[], env: ArrayLike<number>, hop: number, spans: Region[]): VisemeKey[] {
  const MAX_SHIFT = 0.12, MIN_GAP = 0.07, COST = 0.4; // s, s, loudness per second of shift
  const anchors: [number, number][] = [];
  for (const sp of spans) {
    const nucs = keys.filter((k) => k.nuc && k.time + k.dur / 2 >= sp.start && k.time + k.dur / 2 < sp.end).map((k) => k.time + k.dur / 2);
    if (!nucs.length) continue;
    const f0 = Math.ceil(sp.start / hop), f1 = Math.min(env.length - 1, Math.floor(sp.end / hop));
    if (f1 - f0 < 2) continue;
    const gap = Math.max(1, Math.round(MIN_GAP / hop)), N = nucs.length, F = f1 - f0 + 1;
    // DP: best[i][f] = best score with nucleus i at frame f0+f; nuclei strictly ordered, >= gap frames apart.
    const best = Array.from({ length: N }, () => new Float64Array(F).fill(-Infinity));
    const from = Array.from({ length: N }, () => new Int32Array(F).fill(-1));
    const score = (i: number, f: number) => {
      const dt = Math.abs((f0 + f) * hop - nucs[i]);
      return dt > MAX_SHIFT ? -Infinity : env[f0 + f] - COST * dt;
    };
    for (let f = 0; f < F; f++) best[0][f] = score(0, f);
    for (let i = 1; i < N; i++) {
      let run = -Infinity, arg = -1;
      for (let f = 0; f < F; f++) {
        const q = f - gap;
        if (q >= 0 && best[i - 1][q] > run) { run = best[i - 1][q]; arg = q; }
        const s = score(i, f);
        if (s > -Infinity && run > -Infinity) { best[i][f] = run + s; from[i][f] = arg; }
      }
    }
    let f = -1, top = -Infinity;
    for (let g = 0; g < F; g++) if (best[N - 1][g] > top) { top = best[N - 1][g]; f = g; }
    if (f < 0) continue; // no consistent placement: keep proportional timing
    const got: number[] = new Array(N);
    for (let i = N - 1; i >= 0; i--) { got[i] = (f0 + f) * hop; f = from[i][f]; }
    anchors.push([sp.start, sp.start]);
    nucs.forEach((c, i) => anchors.push([c, got[i]]));
    anchors.push([sp.end, sp.end]);
  }
  if (!anchors.length) return keys;
  anchors.sort((a, b) => a[0] - b[0]);
  const warp = (t: number) => {
    let i = 0;
    while (i < anchors.length - 1 && anchors[i + 1][0] <= t) i++;
    const [a, b] = anchors[i], n = anchors[i + 1];
    if (!n || t < a || n[0] <= a) return t - a + b;
    return b + ((t - a) / (n[0] - a)) * (n[1] - b);
  };
  return keys.map((k) => {
    const s = warp(k.time), e = warp(k.time + k.dur);
    return { ...k, time: s, dur: Math.max(0.01, e - s) };
  });
}
