// Functional check of personal-expression deltas using synthetic landmark frames (needs `npm run dev`).
import { chromium } from 'playwright';
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(process.argv[2] ?? 'http://localhost:5173');
const r = await page.evaluate(async () => {
  const { computeExpressions } = await import('/src/recon/expressions.ts');
  const { CANON_POS, CHIN, LIPS } = await import('/src/face/canonical.ts');
  const frame = (jaw) => {
    const lm = new Float32Array(478 * 3);
    for (let i = 0; i < 478; i++) {
      const j = i < 468 ? i : 1;
      const moved = jaw && (CHIN.includes(j) || LIPS.outerLower.includes(j) || LIPS.innerLower.includes(j));
      lm[i * 3] = 0.5 + CANON_POS[j * 3] * 0.012;
      lm[i * 3 + 1] = 0.5 - (CANON_POS[j * 3 + 1] - (moved ? 1.2 : 0)) * 0.012 * 16 / 9;
      lm[i * 3 + 2] = -CANON_POS[j * 3 + 2] * 0.012;
    }
    return { time: 0, lm, blend: {}, yaw: 0, pitch: 0, roll: 0, w: 1280, h: 720 };
  };
  const out = computeExpressions([frame(false), frame(false)], [{ name: 'jawOpen', frame: frame(true) }, { name: 'smile', frame: frame(false) }], 65);
  const d = out.jawOpen;
  return { keys: Object.keys(out), chinDy: d[152 * 3 + 1], foreheadD: Math.hypot(d[10 * 3], d[10 * 3 + 1], d[10 * 3 + 2]), smileMax: Math.max(...out.mouthSmileL.map(Math.abs)) };
});
console.log(r);
if (!(r.chinDy < -0.5 && r.foreheadD < 0.05 && r.smileMax < 0.05)) { console.error('FAIL'); process.exit(1); }
console.log('expressions check: ok');
await browser.close();
