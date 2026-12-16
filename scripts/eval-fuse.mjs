// Fusion checks on one scan: shape error vs ground truth per assumed FOV, and the self-calibrated FOV.
// Usage: node scripts/eval-fuse.mjs [--src=/test/realface/x.mp4]   (needs `npm run dev`; GT only for synthetic)
import { chromium } from 'playwright';
const src = process.argv.find(a => a.startsWith('--src='))?.slice(6) ?? 'synthetic';
const browser = await chromium.launch({ channel: 'chromium', args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(`http://localhost:5173/?auto=${encodeURIComponent(src)}&refine=none`);
await page.waitForSelector('text=3D 복원 중', { timeout: 150000 }).catch(async () => { await page.getByText('표정 없이 복원').click(); });
await page.waitForFunction(() => window.__lastScan, null, { timeout: 60000 });
const r = await page.evaluate(async (gt) => {
  const { fuse, fuseAuto } = await import('/src/recon/fuse.ts');
  const { evalShape } = await import('/src/dev/evalShape.ts');
  const obs = window.__lastScan.scanner.obs.flat().map(o => ({ frame: o.frame, quality: o.quality }));
  const out = [];
  for (const hfov of [30, 45, 60, 75, 90]) {
    const f = fuse(obs, hfov);
    out.push({ hfov, reprojPx: +f.errFused.toFixed(2), gt: gt ? (await evalShape(f.verts.slice(0, 468 * 3))).recon : null });
  }
  const t0 = performance.now();
  const a = fuseAuto(obs, 65);
  out.push({ auto: +a.hfov.toFixed(1), dropped: a.dropped, of: obs.length, reprojPx: +a.errFused.toFixed(2), ms: Math.round(performance.now() - t0), gt: gt ? (await evalShape(a.verts.slice(0, 468 * 3))).recon : null });
  return out;
}, src === 'synthetic');
for (const x of r) console.log(JSON.stringify(x));
await browser.close();
