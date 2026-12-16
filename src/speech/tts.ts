// TTS engines (edge / openai via local server, browser speechSynthesis) + gapless playback queue.
import type { ChatSettings, TtsEngine, VisemeKey } from '../types.ts';
import { alignToRegions, alignToWords, estimateDuration, snapToEnvelope, textToVisemes, unitsOf, type Region, type WordTiming } from './hangul.ts';

export interface PreparedSpeech {
  text: string;
  engine: TtsEngine;
  /** Decoded audio (edge/openai). */
  buffer?: AudioBuffer;
  /** Browser engine: utterance to speak (no audio access). */
  utterance?: SpeechSynthesisUtterance;
  timeline: VisemeKey[];
  /** Loudness 0..1 per 10 ms of the audio (edge/openai). */
  loud?: Float32Array;
  /** Seconds (estimated for the browser engine). */
  duration: number;
}

let ctx: AudioContext | null = null;
let analyser: AnalyserNode | null = null;

/** Shared AudioContext; call `unlockAudio()` from a user gesture once. */
export function getAudioContext(): AudioContext {
  if (!ctx) {
    ctx = new AudioContext({ latencyHint: 'interactive' });
    analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    analyser.smoothingTimeConstant = 0;
    analyser.connect(ctx.destination);
  }
  return ctx;
}
export function getAnalyser(): AnalyserNode | null { return analyser; }
export async function unlockAudio(): Promise<void> {
  const c = getAudioContext();
  if (c.state !== 'running') await c.resume();
}

/** Context time of the sample currently reaching the speakers (latency-compensated). */
export function heardTime(): number {
  const c = getAudioContext();
  const ts = c.getOutputTimestamp?.();
  if (ts && ts.contextTime && ts.performanceTime) {
    return ts.contextTime + Math.max(0, performance.now() - ts.performanceTime) / 1000;
  }
  return c.currentTime - (c.outputLatency || 0) - (c.baseLatency || 0);
}

// ---------- synthesis ----------

interface TtsResponse { audio: string; mime: string; words: WordTiming[]; error?: string }

export async function synthesize(text: string, settings: ChatSettings, signal?: AbortSignal): Promise<PreparedSpeech> {
  const engine = settings.ttsEngine;
  if (engine === 'browser') return prepareBrowser(text, settings);
  const res = await fetch('/api/tts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, engine, voice: settings.voice || undefined, rate: settings.rate || 1 }),
    signal,
  });
  const data = (await res.json().catch(() => ({ error: `HTTP ${res.status}` }))) as TtsResponse;
  if (!res.ok || data.error) throw new Error(`TTS failed: ${data.error ?? res.status}`);
  const bytes = Uint8Array.from(atob(data.audio), (c) => c.charCodeAt(0));
  const buffer = await getAudioContext().decodeAudioData(bytes.buffer);
  const regions = voicedRegions(buffer);
  const words = engine === 'edge' && data.words.length ? snapWords(data.words, regions) : null;
  const rough = words ? alignToWords(words) : alignToRegions(text, regions);
  // Proportional placement inside a word is only a guess: pull each syllable onto its loudness peak.
  const env = loudness(buffer);
  const timeline = snapToEnvelope(rough, env, 0.01, words ? words.map((w) => ({ start: w.start, end: w.start + w.dur })) : regions);
  return { text, engine, buffer, timeline, loud: env, duration: buffer.duration };
}

/** 10 ms RMS envelope in dB. */
function envelopeDb(buf: AudioBuffer): number[] {
  const data = buf.getChannelData(0), sr = buf.sampleRate, hop = Math.round(sr * 0.01);
  const db: number[] = [];
  for (let i = 0; i + hop <= data.length; i += hop) {
    let s = 0;
    for (let j = i; j < i + hop; j++) s += data[j] * data[j];
    db.push(10 * Math.log10(s / hop + 1e-12));
  }
  return db;
}

/** Loudness 0..1 per 10 ms (noise floor .. near peak), lightly smoothed (the jaw can't follow 10 ms detail). */
function loudness(buf: AudioBuffer): Float32Array {
  const db = envelopeDb(buf);
  if (!db.length) return new Float32Array(0);
  const sorted = [...db].sort((a, b) => a - b);
  const lo = sorted[Math.floor(sorted.length * 0.1)], hi = sorted[Math.floor(sorted.length * 0.98)];
  const x = db.map((v) => Math.min(1, Math.max(0, (v - lo) / Math.max(1, hi - lo))));
  return Float32Array.from(x, (_, i) => (x[Math.max(0, i - 2)] + x[Math.max(0, i - 1)] + x[i] + x[Math.min(x.length - 1, i + 1)] + x[Math.min(x.length - 1, i + 2)]) / 5);
}

/** Voiced regions from a 10 ms RMS envelope with adaptive threshold, gap filling and min length. */
export function voicedRegions(buf: AudioBuffer): Region[] {
  const db = envelopeDb(buf);
  if (!db.length) return [];
  const sorted = [...db].sort((a, b) => a - b);
  const floor = sorted[Math.floor(sorted.length * 0.1)], peak = sorted[Math.floor(sorted.length * 0.98)];
  const thr = Math.max(floor + 10, peak - 35);
  const regs: Region[] = [];
  let st = -1;
  db.forEach((v, i) => {
    if (v > thr && st < 0) st = i;
    if ((v <= thr || i === db.length - 1) && st >= 0) { regs.push({ start: st * 0.01, end: (i + 1) * 0.01 }); st = -1; }
  });
  // merge gaps < 80 ms (stops/closures inside words), drop blips < 50 ms
  const merged: Region[] = [];
  for (const r of regs) {
    const last = merged[merged.length - 1];
    if (last && r.start - last.end < 0.08) last.end = r.end;
    else merged.push({ ...r });
  }
  return merged.filter((r) => r.end - r.start >= 0.05);
}

/** Edge word starts after a pause lead the audible onset by ~0.1 s; snap them to the voiced region start. */
function snapWords(words: WordTiming[], regs: Region[]): WordTiming[] {
  return words.map((w) => {
    if (regs.some((r) => r.start <= w.start && r.end > w.start)) return w;
    const r = regs.find((r) => r.start > w.start && r.start - w.start < 0.2 && r.start < w.start + w.dur * 0.5);
    return r ? { ...w, start: r.start, dur: w.start + w.dur - r.start } : w;
  });
}

function prepareBrowser(text: string, settings: ChatSettings): PreparedSpeech {
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'ko-KR';
  u.rate = settings.rate || 1;
  const voices = speechSynthesis.getVoices().filter((v) => v.lang.replace('_', '-').startsWith('ko'));
  u.voice = voices.find((v) => v.name === settings.voice) ?? voices[0] ?? null;
  const duration = estimateDuration(text, u.rate);
  return { text, engine: 'browser', utterance: u, timeline: textToVisemes(text, duration), duration };
}

// ---------- playback queue ----------

interface Chunk {
  p: PreparedSpeech;
  /** audio: context time; browser: performance seconds (set on start). */
  start: number;
  end: number;
  source?: AudioBufferSourceNode;
  // browser clock re-sync from onboundary
  anchorReal: number; anchorTl: number; rateK: number;
}

let gen = 0;
let tail: Promise<unknown> = Promise.resolve();
let playhead = 0;
let lastEnded: Promise<void> = Promise.resolve();
const chunks: Chunk[] = [];
const timers = new Set<number>();
const cancels = new Set<() => void>();

/**
 * Queue speech for playback in order. Accepts a promise so synthesis of the next sentence overlaps
 * playback of the current one. Resolves when the chunk finishes (or is stopped); rejects if synthesis fails.
 */
export function enqueue(prepared: PreparedSpeech | Promise<PreparedSpeech>, onStart?: () => void): Promise<void> {
  const myGen = gen;
  const done = tail.then(async () => {
    const p = await prepared;
    if (myGen !== gen) return;
    return p.buffer ? scheduleAudio(p, onStart) : scheduleBrowser(p, onStart);
  });
  tail = done.catch(() => {}); // a failed chunk doesn't block the rest
  return done.then(() => {});
}

function scheduleAudio(p: PreparedSpeech, onStart?: () => void): Promise<void> {
  const c = getAudioContext();
  void c.resume();
  const src = c.createBufferSource();
  src.buffer = p.buffer!;
  src.connect(analyser!);
  const start = Math.max(c.currentTime + 0.03, playhead);
  src.start(start);
  playhead = start + p.duration;
  const ch: Chunk = { p, start, end: playhead, source: src, anchorReal: 0, anchorTl: 0, rateK: 1 };
  chunks.push(ch);
  if (onStart) {
    const id = window.setTimeout(() => { timers.delete(id); onStart(); }, Math.max(0, (start - heardTime()) * 1000));
    timers.add(id);
  }
  const ended = new Promise<void>((resolve) => {
    const fin = () => { cancels.delete(fin); drop(ch); resolve(); };
    cancels.add(fin);
    src.onended = fin;
  });
  lastEnded = ended;
  return ended;
}

async function scheduleBrowser(p: PreparedSpeech, onStart?: () => void): Promise<void> {
  const myGen = gen;
  await lastEnded; // browser speech can't be scheduled sample-accurately; wait for audio before it
  if (myGen !== gen) return;
  const u = p.utterance!;
  const ch: Chunk = { p, start: Infinity, end: Infinity, anchorReal: 0, anchorTl: 0, rateK: 1 };
  const text = p.text, total = unitsOf(text) || 1;
  const queued = performance.now() / 1000;
  let dog = 0;
  const ended = new Promise<void>((resolve) => {
    const fin = () => { clearInterval(dog); cancels.delete(fin); drop(ch); resolve(); };
    cancels.add(fin);
    u.onstart = () => {
      const now = performance.now() / 1000;
      Object.assign(ch, { start: now, end: now + p.duration, anchorReal: now, anchorTl: 0 });
      chunks.push(ch);
      onStart?.();
    };
    u.onboundary = (e) => {
      // re-anchor the estimated timeline at the spoken character position
      const now = performance.now() / 1000;
      const tl = (unitsOf(text.slice(0, e.charIndex)) / total) * p.duration;
      const elapsed = now - ch.start;
      if (elapsed > 0.2 && tl > 0) ch.rateK = Math.min(2, Math.max(0.5, tl / elapsed));
      ch.anchorReal = now; ch.anchorTl = tl;
      ch.end = now + (p.duration - tl) / ch.rateK;
    };
    u.onend = u.onerror = fin;
    // watchdog: some platforms never fire onstart/onend (no voices, headless)
    dog = window.setInterval(() => {
      const now = performance.now() / 1000;
      if ((ch.start === Infinity && now - queued > 4) || now > ch.end + 3 + p.duration) { speechSynthesis.cancel(); fin(); }
    }, 500);
  });
  lastEnded = ended;
  speechSynthesis.speak(u);
  return ended;
}

function drop(ch: Chunk) {
  const i = chunks.indexOf(ch);
  if (i >= 0) chunks.splice(i, 1);
}

/** Interrupt: stop everything playing or queued. */
export function stopAll(): void {
  gen++;
  for (const ch of chunks) { try { ch.source?.stop(); } catch { /* not started */ } }
  if (typeof speechSynthesis !== 'undefined') speechSynthesis.cancel();
  timers.forEach((id) => clearTimeout(id));
  timers.clear();
  [...cancels].forEach((f) => f());
  chunks.length = 0;
  playhead = 0;
  tail = Promise.resolve();
  lastEnded = Promise.resolve();
}

export function isSpeaking(): boolean { return chunks.length > 0; }

/** Active chunk and its local timeline time, on the heard clock. */
export function playbackPosition(): { p: PreparedSpeech; t: number } | null {
  if (!chunks.length) return null;
  const b = chunks.find((c) => !c.source);
  if (b) {
    const now = performance.now() / 1000;
    return { p: b.p, t: b.anchorTl + (now - b.anchorReal) * b.rateK };
  }
  const h = heardTime();
  // last chunk whose start has been reached; before the first one, report it with negative t
  let cur = chunks[0];
  for (const c of chunks) if (c.start <= h) cur = c;
  return { p: cur.p, t: h - cur.start };
}
