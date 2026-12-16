// Lip-sync timing check against real TTS audio (needs `npm run dev` for /api/tts).
// For each sentence: correlation between predicted jaw opening (viseme timeline) and the audio loudness envelope,
// the lag that maximises it, and how far vowel centres sit from the nearest loudness peak.
// Usage: node scripts/eval-lipsync.mjs [http://localhost:5173] [edge|openai]
import { chromium } from 'playwright';

const url = process.argv[2] ?? 'http://localhost:5173';
const engine = process.argv[3] ?? 'edge';
const SENTENCES = [
  '안녕하세요, 오늘 기분은 어때요? 밥은 먹었어요?',
  '저는 요즘 아침마다 공원에서 산책을 하고 있어요.',
  '맞아요, 그건 정말 멋진 생각이네요! 바로 해 봐요.',
  '음, 잘 모르겠지만 아마 내일 비가 올 것 같아요.',
  '우리 같이 부산에 가서 바다를 보면 좋겠어요.',
  '말씀하신 문제는 생각보다 간단하게 풀 수 있습니다.',
];

const browser = await chromium.launch({ executablePath: process.env.PW_CHROMIUM || undefined });
const page = await browser.newPage();
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(url, { waitUntil: 'networkidle' });
await page.waitForTimeout(1500);

const res = await page.evaluate(async ({ SENTENCES, engine, ANT, TA, TR, MA, MR, LA, LB, LL }) => {
  const tts = await import('/src/speech/tts.ts');
  const { sampleTimeline } = await import('/src/speech/lipsync.ts');
  // jawOpen per viseme (as src/rig/animator.ts VISEME_SHAPES), the visible "openness" of the mouth.
  const JAW = { PP: 0, FF: 0.1, TH: 0.15, DD: 0.22, kk: 0.26, CH: 0.15, SS: 0.08, nn: 0.15, RR: 0.16, aa: 0.62, E: 0.36, I: 0.18, O: 0.4, U: 0.14 };
  const VOWEL = new Set(['aa', 'E', 'I', 'O', 'U']);
  const out = [];
  for (const text of SENTENCES) {
    const p = await tts.synthesize(text, { ttsEngine: engine, voice: '', rate: 1 });
    const d = p.buffer.getChannelData(0), sr = p.buffer.sampleRate, hop = Math.round(sr * 0.01), n = Math.floor(d.length / hop);
    const env = new Float64Array(n), open = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0; for (let j = i * hop; j < (i + 1) * hop; j++) s += d[j] * d[j];
      env[i] = Math.max(0, (10 * Math.log10(s / hop + 1e-12) + 55) / 45);
      const w = sampleTimeline(p.timeline, i * 0.01);
      open[i] = Object.entries(w).reduce((a, [v, k]) => a + (JAW[v] ?? 0) * k, 0);
    }
    // light smoothing of the envelope (the jaw can't follow 10 ms detail)
    const sm = env.map((_, i) => { let s = 0, c = 0; for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < n) { s += env[j]; c++; } return s / c; });
    const corr = lag => { // open(t) vs env(t + lag)
      let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, c = 0;
      for (let i = 0; i < n; i++) { const j = i + lag; if (j < 0 || j >= n) continue; const a = open[i], b = sm[j]; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b; c++; }
      const cov = sab / c - (sa / c) * (sb / c), va = saa / c - (sa / c) ** 2, vb = sbb / c - (sb / c) ** 2;
      return cov / Math.sqrt(va * vb + 1e-12);
    };
    let best = 0; for (let l = -15; l <= 15; l++) if (corr(l) > corr(best)) best = l;
    // Runtime chain at 100 fps: timeline sampled ANTICIPATE ahead, per-viseme smoothing (lipsync.ts), jaw mapping,
    // then the animator's mouth smoothing. Lag of what the viewer sees vs the audio.
    const rt = new Float64Array(n); const sv = {}; let jaw = 0;
    const ex = (tau) => 1 - Math.exp(-0.01 / tau);
    for (let i = 0; i < n; i++) {
      const tg = sampleTimeline(p.timeline, i * 0.01 + ANT);
      for (const v of new Set([...Object.keys(sv), ...Object.keys(tg)])) { const c = sv[v] ?? 0, g = tg[v] ?? 0; sv[v] = c + (g - c) * ex(g > c ? (v === 'PP' ? 0.015 : TA) : TR); }
      const lv = sm[Math.min(n - 1, i + Math.round(+(LL) / 0.01))] ?? 0;
      const j = Object.entries(sv).reduce((a, [v, k]) => a + (JAW[v] ?? 0) * k, 0) * (LA + LB * lv);
      jaw += (j - jaw) * ex(j > jaw ? MA : MR); rt[i] = jaw;
    }
    const corrRt = lag => { let sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0, c = 0; for (let i = 0; i < n; i++) { const j = i + lag; if (j < 0 || j >= n) continue; const a = rt[i], b = sm[j]; sa += a; sb += b; saa += a * a; sbb += b * b; sab += a * b; c++; } const cov = sab / c - (sa / c) * (sb / c); return cov / Math.sqrt((saa / c - (sa / c) ** 2) * (sbb / c - (sb / c) ** 2) + 1e-12); };
    let bestRt = 0; for (let l = -15; l <= 15; l++) if (corrRt(l) > corrRt(bestRt)) bestRt = l;
    // vowel centres vs nearest envelope peak (within 150 ms)
    const peaks = []; for (let i = 2; i < n - 2; i++) if (sm[i] >= sm[i - 1] && sm[i] >= sm[i + 1] && sm[i] >= sm[i - 2] && sm[i] >= sm[i + 2] && sm[i] > 0.4) peaks.push(i * 0.01);
    const errs = p.timeline.filter(k => VOWEL.has(k.viseme)).map(k => { const c = k.time + k.dur / 2; const e = peaks.reduce((m, x) => Math.abs(x - c) < Math.abs(m) ? x - c : m, 1); return e; }).filter(e => Math.abs(e) < 0.15);
    const mae = errs.reduce((a, e) => a + Math.abs(e), 0) / Math.max(1, errs.length);
    out.push({ text: text.slice(0, 14), corr0: +corr(0).toFixed(3), bestLagMs: best * 10, corrBest: +corr(best).toFixed(3), vowelPeakMaeMs: Math.round(mae * 1000), vowels: errs.length, rtCorr0: +corrRt(0).toFixed(3), rtLagMs: bestRt * 10 });
  }
  return out;
}, { SENTENCES, engine, ANT: +(process.env.ANT ?? 0.14), TA: +(process.env.TA ?? 0.05), TR: +(process.env.TR ?? 0.1), MA: +(process.env.MA ?? 0.045), MR: +(process.env.MR ?? 0.07), LA: +(process.env.LA ?? 0.6), LB: +(process.env.LB ?? 0.6), LL: +(process.env.LL ?? 0.04) });
console.table(res);
const avg = k => (res.reduce((a, r) => a + r[k], 0) / res.length).toFixed(3);
console.log('MEAN corr0', avg('corr0'), 'corrBest', avg('corrBest'), 'lagMs', avg('bestLagMs'), 'vowelPeakMaeMs', avg('vowelPeakMaeMs'), 'rtCorr0', avg('rtCorr0'), 'rtLagMs', avg('rtLagMs'));
await browser.close();
