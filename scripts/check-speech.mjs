// End-to-end speech check in headless Chromium against a running `npm run dev`.
// Usage: node scripts/check-speech.mjs [http://localhost:5173] [model]
import { chromium } from 'playwright';

const url = process.argv[2] ?? 'http://localhost:5173';
const model = process.argv[3] ?? 'google/gemini-2.5-flash';
// Set PW_CHROMIUM=/path/to/chrome to use an already-installed Chromium instead of Playwright's default.
const browser = await chromium.launch({
  executablePath: process.env.PW_CHROMIUM || undefined,
  args: ['--autoplay-policy=no-user-gesture-required'],
});
const page = await browser.newPage();
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
await page.goto(url, { waitUntil: 'networkidle' });
await page.waitForTimeout(1500); // let Vite finish dep-optimization reloads

const out = await page.evaluate(async (model) => {
  const tts = await import('/src/speech/tts.ts');
  const { getMouthState } = await import('/src/speech/lipsync.ts');
  const { Conversation } = await import('/src/llm/conversation.ts');
  await tts.unlockAudio();
  const base = { model, apiKey: '', voice: '', rate: 1 };
  const fmt = (m) => Object.entries(m.visemes).filter(([, w]) => w > 0.05).sort((a, b) => b[1] - a[1])
    .map(([v, w]) => `${v}:${w.toFixed(2)}`).join(' ');

  // sample the mouth every frame until `done` settles (+ decay tail)
  async function sampleWhile(done) {
    const rows = [];
    let fin = false;
    done.finally(() => setTimeout(() => { fin = true; }, 300));
    const t0 = performance.now();
    while (!fin) {
      await new Promise((r) => requestAnimationFrame(r));
      const m = getMouthState();
      rows.push({ t: Math.round(performance.now() - t0), speaking: m.speaking, level: +m.level.toFixed(2), v: fmt(m) });
    }
    return rows;
  }

  const res = {};
  for (const engine of ['edge', 'openai']) {
    const t0 = performance.now();
    const p = await tts.synthesize('안녕하세요. 오늘 기분은 어떠세요?', { ...base, ttsEngine: engine });
    const synthMs = Math.round(performance.now() - t0);
    const rows = await sampleWhile(tts.enqueue(p));
    const distinct = new Set(rows.map((r) => r.v.split(' ')[0]).filter(Boolean));
    res[engine] = {
      synthMs, duration: +p.duration.toFixed(2), keys: p.timeline.length,
      firstKeys: p.timeline.slice(0, 6).map((k) => `${k.viseme}@${k.time.toFixed(2)}+${k.dur.toFixed(2)}`).join(' '),
      frames: rows.length, speakingFrames: rows.filter((r) => r.speaking).length,
      maxLevel: Math.max(...rows.map((r) => r.level)), dominantVisemes: [...distinct].join(','),
      sample: rows.filter((_, i) => i % 12 === 0).slice(0, 14),
      last: rows[rows.length - 1],
    };
  }

  // full conversation round trip
  const log = [];
  const t0 = performance.now();
  const ts = () => Math.round(performance.now() - t0);
  let subtitle = '';
  const conv = new Conversation({
    onState: (s) => log.push(`${ts()}ms state=${s}`),
    onUserText: (t, f) => log.push(`${ts()}ms user(${f ? 'final' : 'interim'})=${t}`),
    onAssistantText: (t) => { subtitle = t; },
    onCue: (c) => log.push(`${ts()}ms cue=${JSON.stringify(c)} | subtitle so far: ${subtitle.slice(-40)}`),
    onError: (e) => log.push(`${ts()}ms ERROR ${e}`),
  }, () => ({ ...base, ttsEngine: 'edge' }));
  const turn = conv.sendText('안녕? 오늘 기분 어때?');
  const rows = await sampleWhile(turn);
  res.conversation = {
    log, subtitle, history: conv.history,
    speakingFrames: rows.filter((r) => r.speaking).length, maxLevel: Math.max(...rows.map((r) => r.level)),
  };

  // interruption: start a turn, interrupt once speaking
  const log2 = [];
  const conv2 = new Conversation({
    onState: (s) => log2.push(`${ts()}ms state=${s}`), onUserText() {}, onAssistantText() {}, onCue() {},
    onError: (e) => log2.push(`ERROR ${e}`),
  }, () => ({ ...base, ttsEngine: 'edge' }));
  void conv2.sendText('너에 대해 길게 다섯 문장으로 말해줘.');
  while (!log2.some((l) => l.endsWith('speaking'))) await new Promise((r) => setTimeout(r, 50));
  await new Promise((r) => setTimeout(r, 800));
  conv2.interrupt();
  await new Promise((r) => setTimeout(r, 400));
  res.interrupt = { log: log2, speakingAfter: tts.isSpeaking(), mouthAfter: getMouthState(), history: conv2.history.map((m) => `${m.role}: ${m.content.slice(0, 60)}`) };
  return res;
}, model);

console.log(JSON.stringify(out, null, 2));
await browser.close();
